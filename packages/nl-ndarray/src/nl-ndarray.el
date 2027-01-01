;;; nl-ndarray.el --- NumPy-like arrays for NeLisp -*- lexical-binding: t; -*-

;; Version: 0.2.0
;; Keywords: numpy, array, matrix, math

;;; Commentary:

;; An array is a record of a shape (list), a type (`float', `int' or `bool')
;; and a flat row-major data vector.  There are no views: every function
;; returns a fresh array, except those whose names end in `!'.
;; A bool element is t or :false.

;;; Code:

(require 'cl-lib)

(define-error 'nl-ndarray-error "nl-ndarray error")

(cl-defstruct (nl-ndarray (:constructor nl-ndarray--make (shape type data))
                          (:copier nil))
  shape type data)

(defun nl-ndarray--error (fmt &rest args)
  "Signal `nl-ndarray-error' with the message made of FMT and ARGS."
  (signal 'nl-ndarray-error (list (apply #'format fmt args))))

;;;; Types

(defun nl-ndarray--truth (x)
  "Return non-nil when the element X counts as true."
  (cond ((eq x t) t)
        ((eq x :false) nil)
        ((null x) nil)
        (t (not (= x 0)))))

(defun nl-ndarray--cast (x type)
  "Convert the scalar X to TYPE."
  (cond ((eq type 'float)
         (cond ((floatp x) x)
               ((integerp x) (float x))
               ((eq x t) 1.0)
               ((eq x :false) 0.0)
               (t (nl-ndarray--error "not a number: %S" x))))
        ((eq type 'int)
         (cond ((integerp x) x)
               ((floatp x)
                (if (or (isnan x) (= x 1.0e+INF) (= x -1.0e+INF))
                    (nl-ndarray--error "cannot convert %S to int" x)
                  (truncate x)))
               ((eq x t) 1)
               ((eq x :false) 0)
               (t (nl-ndarray--error "not a number: %S" x))))
        ((eq type 'bool) (if (nl-ndarray--truth x) t :false))
        (t (nl-ndarray--error "unknown type: %S" type))))

(defun nl-ndarray--scalar-type (x)
  "Return the array type of the scalar X."
  (cond ((floatp x) 'float)
        ((integerp x) 'int)
        ((or (eq x t) (eq x :false)) 'bool)
        (t (nl-ndarray--error "not an element: %S" x))))

(defun nl-ndarray-result-type (t1 t2)
  "Return the type that holds vals of types T1 and T2."
  (cond ((or (eq t1 'float) (eq t2 'float)) 'float)
        ((or (eq t1 'int) (eq t2 'int)) 'int)
        (t 'bool)))

(defun nl-ndarray--cast-data (data type)
  "Return a fresh vector of the elements of DATA converted to TYPE."
  (let* ((n (length data))
         (out (make-vector n 0)))
    (dotimes (i n out)
      (aset out i (nl-ndarray--cast (aref data i) type)))))

(defun nl-ndarray-astype (a type)
  "Return a copy of array A with elements converted to TYPE."
  (let ((a (nl-ndarray-asarray a)))
    (nl-ndarray--make (copy-sequence (nl-ndarray-shape a)) type
                      (if (eq type (nl-ndarray-type a))
                          (copy-sequence (nl-ndarray-data a))
                        (nl-ndarray--cast-data (nl-ndarray-data a) type)))))

;;;; Shapes

(defun nl-ndarray--product (shape)
  "Return the number of elements of SHAPE."
  (let ((n 1))
    (dolist (d shape n)
      (setq n (* n d)))))

(defun nl-ndarray--check-shape (shape)
  "Return SHAPE as a fresh list of non-negative integers."
  (let ((list (if (integerp shape) (list shape) (append shape nil))))
    (dolist (d list)
      (unless (and (integerp d) (>= d 0))
        (nl-ndarray--error "bad shape %S" shape)))
    list))

(defun nl-ndarray--strides (shape)
  "Return the row-major strides of SHAPE."
  (let ((stride 1) strides)
    (dolist (d (reverse shape))
      (push stride strides)
      (setq stride (* stride d)))
    strides))

(defun nl-ndarray--axis (axis rank)
  "Return AXIS of an array of RANK as a number from 0."
  (let ((i (if (< axis 0) (+ axis rank) axis)))
    (unless (and (>= i 0) (< i rank))
      (nl-ndarray--error "axis %d is out of range for rank %d" axis rank))
    i))

(defun nl-ndarray--replace-nth (list n vals)
  "Return LIST with element N replaced by the elements of VALS."
  (let ((i 0) out)
    (dolist (x list)
      (if (= i n)
          (dolist (v vals) (push v out))
        (push x out))
      (setq i (1+ i)))
    (nreverse out)))

(defun nl-ndarray--offsets (offsets base)
  "Return the flat source offsets selected by OFFSETS.
OFFSETS is a list with one vector per result axis; each result element
is at BASE plus the sum of one entry of every vector, in row-major order."
  (let ((cur (vector base)))
    (dolist (offs offsets cur)
      (let* ((n (length cur))
             (m (length offs))
             (next (make-vector (* n m) 0))
             (k 0))
        (dotimes (i n)
          (let ((b (aref cur i)))
            (dotimes (j m)
              (aset next k (+ b (aref offs j)))
              (setq k (1+ k)))))
        (setq cur next)))))

(defun nl-ndarray--gather (data offsets base)
  "Return the vector of elements of DATA at OFFSETS from BASE."
  (let* ((index (nl-ndarray--offsets offsets base))
         (n (length index)))
    (dotimes (i n index)
      (aset index i (aref data (aref index i))))))

(defun nl-ndarray--axis-offsets (n stride)
  "Return the offsets of N steps of STRIDE."
  (let ((v (make-vector n 0)))
    (dotimes (i n v)
      (aset v i (* i stride)))))

(defun nl-ndarray--identity-offsets (shape)
  "Return the per-axis offsets that select all of an array of SHAPE."
  (cl-mapcar #'nl-ndarray--axis-offsets shape (nl-ndarray--strides shape)))

;;;; Making

(defun nl-ndarray-full (shape value &optional type)
  "Return an array of SHAPE filled with VALUE, of TYPE or VALUE's type."
  (let* ((shape (nl-ndarray--check-shape shape))
         (type (or type (nl-ndarray--scalar-type value))))
    (nl-ndarray--make shape type
                      (make-vector (nl-ndarray--product shape)
                                   (nl-ndarray--cast value type)))))

(defun nl-ndarray-zeros (shape &optional type)
  "Return an array of zeros of SHAPE and TYPE (default float)."
  (nl-ndarray-full shape 0 (or type 'float)))

(defun nl-ndarray-ones (shape &optional type)
  "Return an array of ones of SHAPE and TYPE (default float)."
  (nl-ndarray-full shape 1 (or type 'float)))

(defun nl-ndarray-scalar (value &optional type)
  "Return the array of rank 0 holding VALUE."
  (nl-ndarray-full nil value type))

(defun nl-ndarray--nested-shape (x)
  "Return the shape of the nested lists or vectors X."
  (cond ((or (consp x) (vectorp x))
         (let ((n (length x)))
           (if (= n 0) (list 0)
             (cons n (nl-ndarray--nested-shape (elt x 0))))))
        ((null x) (list 0))
        (t nil)))

(defun nl-ndarray-from (nested &optional type)
  "Return an array made from the NESTED lists or vectors, or a scalar.
An empty list or vector is an empty axis.  TYPE is inferred when nil."
  (let* ((shape (nl-ndarray--nested-shape nested))
         (data (make-vector (nl-ndarray--product shape) 0))
         (k 0)
         (seen nil))
    (cl-labels
        ((walk (x dims)
           (if (null dims)
               (progn
                 (when (or (consp x) (vectorp x) (null x))
                   (nl-ndarray--error "ragged nested data"))
                 (let ((s (nl-ndarray--scalar-type x)))
                   (setq seen (if seen (nl-ndarray-result-type seen s) s)))
                 (aset data k x)
                 (setq k (1+ k)))
             (unless (and (or (listp x) (vectorp x))
                          (= (length x) (car dims)))
               (nl-ndarray--error "ragged nested data"))
             (if (listp x)
                 (dolist (e x) (walk e (cdr dims)))
               (dotimes (i (length x)) (walk (aref x i) (cdr dims)))))))
      (walk nested shape))
    (let ((type (or type seen 'float)))
      (dotimes (i (length data))
        (aset data i (nl-ndarray--cast (aref data i) type)))
      (nl-ndarray--make shape type data))))

(defun nl-ndarray-asarray (x &optional type)
  "Return X as an array, X itself when it is one of TYPE."
  (cond ((nl-ndarray-p x)
         (if (or (null type) (eq type (nl-ndarray-type x)))
             x
           (nl-ndarray-astype x type)))
        (t (nl-ndarray-from x type))))

(defun nl-ndarray-make (shape data &optional type)
  "Return an array of SHAPE with the elements of the sequence DATA."
  (let* ((shape (nl-ndarray--check-shape shape))
         (data (vconcat data))
         (n (length data)))
    (unless (= n (nl-ndarray--product shape))
      (nl-ndarray--error "%d elements do not fill shape %S" n shape))
    (unless type
      (dotimes (i n)
        (let ((s (nl-ndarray--scalar-type (aref data i))))
          (setq type (if type (nl-ndarray-result-type type s) s))))
      (unless type (setq type 'float)))
    (nl-ndarray--make shape type (nl-ndarray--cast-data data type))))

(defun nl-ndarray-copy (a)
  "Return a copy of array A."
  (nl-ndarray-astype a (nl-ndarray-type a)))

(defun nl-ndarray-eye (n &optional m k type)
  "Return the N by M array with ones on diagonal K, zeros elsewhere."
  (let* ((m (or m n))
         (k (or k 0))
         (a (nl-ndarray-zeros (list n m) type))
         (one (nl-ndarray--cast 1 (nl-ndarray-type a)))
         (data (nl-ndarray-data a)))
    (dotimes (i n a)
      (let ((j (+ i k)))
        (when (and (>= j 0) (< j m))
          (aset data (+ (* i m) j) one))))))

(defun nl-ndarray-arange (start &optional stop step)
  "Return the numbers from START below STOP by STEP.
With one argument it counts from 0 below START."
  (unless stop (setq stop start start 0))
  (setq step (or step 1))
  (when (= step 0) (nl-ndarray--error "arange: step is zero"))
  (let* ((float (or (floatp start) (floatp stop) (floatp step)))
         (n (if float
                (let ((q (/ (- stop start) (float step))))
                  (when (or (isnan q) (= q 1.0e+INF))
                    (nl-ndarray--error "arange: the length is not finite"))
                  (max 0 (if (= q -1.0e+INF) 0 (ceiling q))))
              (max 0 (ceiling (/ (float (- stop start)) step)))))
         (data (make-vector n 0)))
    (if float
        (let* ((first (float start))
               (delta (- (float (+ start step)) first)))
          (dotimes (i n)
            (aset data i (cond ((= i 0) first)
                               ((= i 1) (float (+ start step)))
                               (t (+ first (* i delta)))))))
      (dotimes (i n)
        (aset data i (+ start (* i step)))))
    (nl-ndarray--make (list n) (if float 'float 'int) data)))

(cl-defun nl-ndarray-linspace (start stop &optional (num 50) &key (endpoint t))
  "Return NUM evenly spaced floats from START to STOP.
STOP is left out when ENDPOINT is nil."
  (when (< num 0) (nl-ndarray--error "linspace: negative count"))
  (let* ((start (float start))
         (stop (float stop))
         (div (if endpoint (1- num) num))
         (delta (- stop start))
         (step (and (> div 0) (/ delta div)))
         (data (make-vector num 0.0)))
    (dotimes (i num)
      (let ((x (float i)))
        (aset data i
              (+ start (cond ((null step) (* x delta))
                             ((= step 0.0) (* (/ x div) delta))
                             (t (* x step)))))))
    (when (and endpoint (> num 1))
      (aset data (1- num) stop))
    (nl-ndarray--make (list num) 'float data)))

;;;; Reading

(defun nl-ndarray-rank (a)
  "Return the number of axes of A."
  (length (nl-ndarray-shape a)))

(defun nl-ndarray-size (a)
  "Return the number of elements of A."
  (length (nl-ndarray-data a)))

(defun nl-ndarray-ref (a &rest indices)
  "Return the element of array A at INDICES, one integer per axis."
  (let ((shape (nl-ndarray-shape a))
        (offset 0))
    (unless (= (length indices) (length shape))
      (nl-ndarray--error "%d indices for shape %S" (length indices) shape))
    (dolist (i indices)
      (let ((d (car shape)))
        (unless (and (integerp i) (< i d) (>= i (- d)))
          (nl-ndarray--error "index %S is out of bounds for size %d" i d))
        (setq offset (+ (* offset d) (if (< i 0) (+ i d) i))
              shape (cdr shape))))
    (aref (nl-ndarray-data a) offset)))

(defun nl-ndarray-item (a)
  "Return the only element of A."
  (unless (= (nl-ndarray-size a) 1)
    (nl-ndarray--error "item: shape %S has not one element" (nl-ndarray-shape a)))
  (aref (nl-ndarray-data a) 0))

(defun nl-ndarray-to-list (a)
  "Return the elements of A as nested lists; a scalar for rank 0."
  (let ((data (nl-ndarray-data a)))
    (cl-labels
        ((walk (dims offset stride)
           (if (null dims)
               (aref data offset)
             (let ((inner (/ stride (max 1 (car dims))))
                   (i (car dims))
                   out)
               (while (> i 0)
                 (setq i (1- i))
                 (push (walk (cdr dims) (+ offset (* i inner)) inner) out))
               out))))
      (let ((shape (nl-ndarray-shape a)))
        (walk shape 0 (nl-ndarray--product shape))))))

(defun nl-ndarray-equal (a b)
  "Return non-nil when A and B have the same shape, type and elements.
A nan equals a nan here."
  (and (equal (nl-ndarray-shape a) (nl-ndarray-shape b))
       (eq (nl-ndarray-type a) (nl-ndarray-type b))
       (let ((x (nl-ndarray-data a))
             (y (nl-ndarray-data b))
             (i 0)
             (same t))
         (while (and same (< i (length x)))
           (let ((p (aref x i))
                 (q (aref y i)))
             (setq same (cond ((eq p q) t)
                              ((floatp p) (or (= p q) (and (isnan p) (isnan q))))
                              ((integerp p) (= p q))
                              (t nil))
                   i (1+ i))))
         same)))

;;;; Changing the shape

(defun nl-ndarray-reshape (a &rest shape)
  "Return A with the new SHAPE (integers or one list); -1 is inferred."
  (let* ((a (nl-ndarray-asarray a))
         (shape (if (and (= (length shape) 1) (listp (car shape)))
                    (car shape)
                  shape))
         (size (nl-ndarray-size a))
         (known 1)
         (unknown 0))
    (dolist (d shape)
      (cond ((eql d -1) (setq unknown (1+ unknown)))
            ((and (integerp d) (>= d 0)) (setq known (* known d)))
            (t (nl-ndarray--error "bad shape %S" shape))))
    (when (= unknown 1)
      (unless (and (> known 0) (= 0 (% size known)))
        (nl-ndarray--error "cannot reshape size %d into %S" size shape))
      (setq shape (mapcar (lambda (d) (if (eql d -1) (/ size known) d)) shape)))
    (unless (and (<= unknown 1) (= size (nl-ndarray--product shape)))
      (nl-ndarray--error "cannot reshape %S into %S" (nl-ndarray-shape a) shape))
    (nl-ndarray--make (copy-sequence shape) (nl-ndarray-type a)
                      (copy-sequence (nl-ndarray-data a)))))

(defun nl-ndarray-ravel (a)
  "Return the elements of A as an array of one axis."
  (nl-ndarray-reshape a (list -1)))

(defun nl-ndarray--select (a offsets &optional base shape)
  "Return the array of the elements of A at OFFSETS from BASE.
Its shape is SHAPE, or the lengths of the vectors of OFFSETS."
  (nl-ndarray--make (or shape (mapcar #'length offsets))
                    (nl-ndarray-type a)
                    (nl-ndarray--gather (nl-ndarray-data a) offsets (or base 0))))

(defun nl-ndarray-transpose (a &optional axes)
  "Return A with its axes permuted by AXES, reversed when AXES is nil."
  (let* ((a (nl-ndarray-asarray a))
         (rank (nl-ndarray-rank a))
         (axes (if axes
                   (mapcar (lambda (x) (nl-ndarray--axis x rank)) axes)
                 (reverse (number-sequence 0 (1- rank)))))
         (offsets (vconcat (nl-ndarray--identity-offsets (nl-ndarray-shape a)))))
    (unless (and (= (length axes) rank)
                 (= (length (delete-dups (copy-sequence axes))) rank))
      (nl-ndarray--error "transpose: bad axes %S for rank %d" axes rank))
    (nl-ndarray--select a (mapcar (lambda (i) (aref offsets i)) axes))))

(defun nl-ndarray-swapaxes (a i j)
  "Return A with axes I and J exchanged."
  (let* ((a (nl-ndarray-asarray a))
         (rank (nl-ndarray-rank a))
         (i (nl-ndarray--axis i rank))
         (j (nl-ndarray--axis j rank)))
    (nl-ndarray-transpose
     a (mapcar (lambda (k) (cond ((= k i) j) ((= k j) i) (t k)))
               (number-sequence 0 (1- rank))))))

(defun nl-ndarray-expand-dims (a axis)
  "Return A with a new axis of length 1 at AXIS."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a))
         (axis (nl-ndarray--axis axis (1+ (length shape)))))
    (nl-ndarray-reshape a (append (cl-subseq shape 0 axis) (list 1)
                                  (nthcdr axis shape)))))

(defun nl-ndarray-squeeze (a &optional axis)
  "Return A without its axes of length 1, or without AXIS only."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a)))
    (if axis
        (let ((i (nl-ndarray--axis axis (length shape))))
          (unless (= (nth i shape) 1)
            (nl-ndarray--error "squeeze: axis %d of %S is not 1" axis shape))
          (nl-ndarray-reshape a (nl-ndarray--replace-nth shape i nil)))
      (nl-ndarray-reshape a (delq 1 (copy-sequence shape))))))

(defun nl-ndarray-broadcast-shapes (&rest shapes)
  "Return the shape that all SHAPES broadcast to."
  (let ((out nil))
    (dolist (shape shapes out)
      (let ((x (reverse out))
            (y (reverse shape))
            (next nil))
        (while (or x y)
          (let ((p (if x (car x) 1))
                (q (if y (car y) 1)))
            (push (cond ((= p q) p)
                        ((= p 1) q)
                        ((= q 1) p)
                        (t (nl-ndarray--error
                            "shapes %S and %S cannot be broadcast together"
                            out shape)))
                  next))
          (setq x (cdr x) y (cdr y)))
        (setq out next)))))

(defun nl-ndarray--broadcast-data (a shape)
  "Return the data of array A broadcast to SHAPE, which must fit.
The result is A's own data when the shape already matches."
  (if (equal (nl-ndarray-shape a) shape)
      (nl-ndarray-data a)
    (let* ((own (nl-ndarray-shape a))
           (pad (- (length shape) (length own)))
           (dims (append (make-list (max 0 pad) 1) own))
           (strides (nl-ndarray--strides dims)))
      (unless (>= pad 0)
        (nl-ndarray--error "cannot broadcast shape %S to %S" own shape))
      (nl-ndarray--gather
       (nl-ndarray-data a)
       (cl-mapcar (lambda (d s target)
                    (cond ((= d target) (nl-ndarray--axis-offsets d s))
                          ((= d 1) (make-vector target 0))
                          (t (nl-ndarray--error
                              "cannot broadcast shape %S to %S" own shape))))
                  dims strides shape)
       0))))

(defun nl-ndarray-broadcast-to (a shape)
  "Return A repeated to the larger SHAPE."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray--check-shape shape))
         (data (nl-ndarray--broadcast-data a shape)))
    (nl-ndarray--make shape (nl-ndarray-type a)
                      (if (eq data (nl-ndarray-data a))
                          (copy-sequence data)
                        data))))

;;;; Joining and splitting

(cl-defun nl-ndarray-concatenate (arrays &key (axis 0))
  "Join ARRAYS along AXIS; with AXIS nil join their flattened elements."
  (unless arrays (nl-ndarray--error "concatenate: no arrays"))
  (let* ((arrays (mapcar #'nl-ndarray-asarray arrays))
         (arrays (if axis arrays (mapcar #'nl-ndarray-ravel arrays)))
         (axis (or axis 0))
         (first (nl-ndarray-shape (car arrays)))
         (rank (length first))
         (axis (nl-ndarray--axis axis rank))
         (type (nl-ndarray-type (car arrays)))
         (total 0))
    (dolist (a arrays)
      (let ((shape (nl-ndarray-shape a)))
        (unless (and (= (length shape) rank)
                     (equal (nl-ndarray--replace-nth shape axis nil)
                            (nl-ndarray--replace-nth first axis nil)))
          (nl-ndarray--error "concatenate: shapes %S and %S differ" first shape))
        (setq total (+ total (nth axis shape))
              type (nl-ndarray-result-type type (nl-ndarray-type a)))))
    (let* ((shape (nl-ndarray--replace-nth first axis (list total)))
           (outer (nl-ndarray--product (cl-subseq first 0 axis)))
           (inner (nl-ndarray--product (nthcdr (1+ axis) first)))
           (out (make-vector (nl-ndarray--product shape) 0))
           (datas (mapcar (lambda (a)
                            (cons (if (eq type (nl-ndarray-type a))
                                      (nl-ndarray-data a)
                                    (nl-ndarray--cast-data (nl-ndarray-data a) type))
                                  (* inner (nth axis (nl-ndarray-shape a)))))
                          arrays))
           (k 0))
      (dotimes (o outer)
        (dolist (d datas)
          (let ((data (car d))
                (n (cdr d)))
            (let ((start (* o n)))
              (dotimes (i n)
                (aset out k (aref data (+ start i)))
                (setq k (1+ k)))))))
      (nl-ndarray--make shape type out))))

(cl-defun nl-ndarray-stack (arrays &key (axis 0))
  "Join ARRAYS of one shape along a new AXIS."
  (unless arrays (nl-ndarray--error "stack: no arrays"))
  (let* ((arrays (mapcar #'nl-ndarray-asarray arrays))
         (shape (nl-ndarray-shape (car arrays))))
    (dolist (a arrays)
      (unless (equal shape (nl-ndarray-shape a))
        (nl-ndarray--error "stack: shapes %S and %S differ" shape (nl-ndarray-shape a))))
    (nl-ndarray-concatenate
     (mapcar (lambda (a) (nl-ndarray-expand-dims a axis)) arrays)
     :axis axis)))

(defun nl-ndarray--take-axis (a axis indices)
  "Return A with only INDICES (a list or vector) along AXIS."
  (let* ((offsets (nl-ndarray--identity-offsets (nl-ndarray-shape a)))
         (stride (nth axis (nl-ndarray--strides (nl-ndarray-shape a))))
         (vector (vconcat (mapcar (lambda (i) (* i stride)) indices))))
    (nl-ndarray--select a (nl-ndarray--replace-nth offsets axis (list vector)))))

(cl-defun nl-ndarray-split (a sections &key (axis 0))
  "Split A along AXIS and return a list of arrays.
SECTIONS is a count that divides the axis evenly, or a list of the
indices where each next part begins."
  (let* ((a (nl-ndarray-asarray a))
         (axis (nl-ndarray--axis axis (nl-ndarray-rank a)))
         (n (nth axis (nl-ndarray-shape a)))
         bounds parts)
    (if (integerp sections)
        (progn
          (unless (and (> sections 0) (= 0 (% n sections)))
            (nl-ndarray--error "split: %d does not divide %d" sections n))
          (dotimes (i (1- sections))
            (push (* (1+ i) (/ n sections)) bounds))
          (setq bounds (nreverse bounds)))
      (setq bounds (mapcar (lambda (i) (nl-ndarray--clip-index i n))
                           (append sections nil))))
    (let ((start 0))
      (dolist (stop (append bounds (list n)))
        (push (nl-ndarray--take-axis
               a axis (and (< start stop) (number-sequence start (1- stop))))
              parts)
        (setq start stop)))
    (nreverse parts)))

(defun nl-ndarray--clip-index (i n)
  "Return the slice bound I of an axis of length N."
  (when (< i 0) (setq i (+ i n)))
  (max 0 (min n i)))

(cl-defun nl-ndarray-repeat (a repeats &key axis)
  "Repeat each element of A along AXIS REPEATS times.
REPEATS is a count or a list with one count per element of the axis.
Without AXIS the flattened array is repeated."
  (let* ((a (nl-ndarray-asarray a))
         (a (if axis a (nl-ndarray-ravel a)))
         (axis (nl-ndarray--axis (or axis 0) (nl-ndarray-rank a)))
         (n (nth axis (nl-ndarray-shape a)))
         (counts (cond ((integerp repeats) (make-list n repeats))
                       ((= (length repeats) 1) (make-list n (elt repeats 0)))
                       (t (append repeats nil))))
         indices)
    (unless (= (length counts) n)
      (nl-ndarray--error "repeat: %d counts for %d elements" (length counts) n))
    (dotimes (i n)
      (let ((c (pop counts)))
        (when (< c 0) (nl-ndarray--error "repeat: negative count"))
        (dotimes (_ c) (push i indices))))
    (nl-ndarray--take-axis a axis (nreverse indices))))

(defun nl-ndarray-tile (a reps)
  "Return A repeated REPS times as a whole along each axis."
  (let* ((a (nl-ndarray-asarray a))
         (reps (nl-ndarray--check-shape reps))
         (rank (max (length reps) (nl-ndarray-rank a)))
         (reps (append (make-list (- rank (length reps)) 1) reps))
         (shape (append (make-list (- rank (nl-ndarray-rank a)) 1)
                        (nl-ndarray-shape a)))
         (a (nl-ndarray-reshape a shape))
         (offsets (cl-mapcar (lambda (d s r)
                               (let ((v (make-vector (* d r) 0)))
                                 (dotimes (i (* d r) v)
                                   (aset v i (* (% i d) s)))))
                             shape (nl-ndarray--strides shape) reps)))
    (nl-ndarray--select a offsets)))

(defun nl-ndarray--axes (axis rank)
  "Return AXIS, a number, a list or nil for all, as a list of axes of RANK."
  (cond ((null axis) (and (> rank 0) (number-sequence 0 (1- rank))))
        ((integerp axis) (list (nl-ndarray--axis axis rank)))
        (t (mapcar (lambda (x) (nl-ndarray--axis x rank)) axis))))

(defun nl-ndarray-flip (a &optional axis)
  "Return A with the order of elements reversed along AXIS (or all axes)."
  (let* ((a (nl-ndarray-asarray a))
         (axes (nl-ndarray--axes axis (nl-ndarray-rank a)))
         (i -1)
         (offsets (mapcar (lambda (v)
                            (setq i (1+ i))
                            (if (memq i axes) (vconcat (reverse (append v nil))) v))
                          (nl-ndarray--identity-offsets (nl-ndarray-shape a)))))
    (nl-ndarray--select a offsets)))

(defun nl-ndarray--rotate (v shift)
  "Return vector V rolled by SHIFT places."
  (let* ((n (length v))
         (out (make-vector n 0)))
    (dotimes (i n out)
      (aset out i (aref v (mod (- i shift) n))))))

(cl-defun nl-ndarray-roll (a shift &key axis)
  "Shift the elements of A by SHIFT places around AXIS.
Without AXIS the flattened array is rolled and the shape kept."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a)))
    (if (null axis)
        (nl-ndarray--make (copy-sequence shape) (nl-ndarray-type a)
                          (nl-ndarray--rotate (nl-ndarray-data a) shift))
      (let ((offsets (nl-ndarray--identity-offsets shape))
            (axis (nl-ndarray--axis axis (length shape))))
        (nl-ndarray--select
         a (nl-ndarray--replace-nth
            offsets axis
            (list (nl-ndarray--rotate (nth axis offsets) shift))))))))

(cl-defun nl-ndarray-pad (a width &key (mode 'constant) (value 0))
  "Return A with WIDTH elements added at the ends of every axis.
WIDTH is a count, a list (BEFORE AFTER), or one such list per axis.
MODE is `constant' (filled with VALUE) or `edge'."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a))
         (widths (cond ((integerp width) (make-list (length shape) (list width width)))
                       ((integerp (car width)) (make-list (length shape) width))
                       (t width)))
         (out-shape (cl-mapcar (lambda (d w) (+ d (nth 0 w) (nth 1 w))) shape widths))
         (fill (and (eq mode 'constant)
                    (nl-ndarray--cast value (nl-ndarray-type a))))
         (offsets
          (cl-mapcar
           (lambda (d s w)
             (let ((v (make-vector (+ d (nth 0 w) (nth 1 w)) 0)))
               (dotimes (i (length v) v)
                 (let ((j (- i (nth 0 w))))
                   (when (and (eq mode 'edge) (= d 0))
                     (nl-ndarray--error "pad: cannot extend an empty axis"))
                   (aset v i (cond ((and (>= j 0) (< j d)) (* j s))
                                   ((eq mode 'edge) (* (if (< j 0) 0 (1- d)) s))
                                   ;; Marks a filled element: the sum of
                                   ;; offsets stays negative.
                                   (t (- (ash 1 50))))))))) 
           shape (nl-ndarray--strides shape) widths))
         (index (nl-ndarray--offsets offsets 0))
         (data (nl-ndarray-data a)))
    (unless (memq mode '(constant edge))
      (nl-ndarray--error "pad: unknown mode %S" mode))
    (dotimes (i (length index))
      (let ((k (aref index i)))
        (aset index i (if (< k 0) fill (aref data k)))))
    (nl-ndarray--make out-shape (nl-ndarray-type a) index)))

;;;; Indexing

(defun nl-ndarray-range (&optional start stop step)
  "Return the index spec of Python's START:STOP:STEP."
  (list :range start stop step))

(defun nl-ndarray--range-indices (start stop step n)
  "Return the indices START:STOP:STEP selects on an axis of length N."
  (let* ((step (or step 1))
         (low (if (< step 0) -1 0))
         (high (if (< step 0) (1- n) n))
         (bound (lambda (x default)
                  (cond ((null x) default)
                        ((< x 0) (max low (+ x n)))
                        (t (min high x)))))
         (i (funcall bound start (if (< step 0) high low)))
         (end (funcall bound stop (if (< step 0) low high)))
         out)
    (when (= step 0) (nl-ndarray--error "slice step is zero"))
    (while (if (< step 0) (> i end) (< i end))
      (push i out)
      (setq i (+ i step)))
    (nreverse out)))

(defun nl-ndarray--index (i n)
  "Return index I of an axis of length N as a number from 0."
  (unless (and (integerp i) (< i n) (>= i (- n)))
    (nl-ndarray--error "index %S is out of bounds for size %d" i n))
  (if (< i 0) (+ i n) i))

(defun nl-ndarray--true-positions (data)
  "Return the list of positions of the true elements of the vector DATA."
  (let ((i (length data))
        out)
    (while (> i 0)
      (setq i (1- i))
      (when (eq (aref data i) t)
        (push i out)))
    out))

(defun nl-ndarray--mask-p (spec)
  "Return non-nil when the index SPEC is a mask."
  (if (nl-ndarray-p spec)
      (eq (nl-ndarray-type spec) 'bool)
    (and (or (consp spec) (vectorp spec))
         (> (length spec) 0)
         (memq (elt spec 0) '(t :false)))))

(defun nl-ndarray--spec (spec n)
  "Return the list of indices that SPEC selects on an axis of length N."
  (cond ((eq spec :all) (and (> n 0) (number-sequence 0 (1- n))))
        ((and (consp spec) (eq (car spec) :range))
         (nl-ndarray--range-indices (nth 1 spec) (nth 2 spec) (nth 3 spec) n))
        ((nl-ndarray--mask-p spec)
         (let ((data (if (nl-ndarray-p spec) (nl-ndarray-data spec) (vconcat spec))))
           (unless (= (length data) n)
             (nl-ndarray--error "mask of %d for an axis of %d" (length data) n))
           (nl-ndarray--true-positions data)))
        (t (let ((data (cond ((nl-ndarray-p spec)
                              (unless (= (nl-ndarray-rank spec) 1)
                                (nl-ndarray--error "an index list needs rank 1"))
                              (nl-ndarray-data spec))
                             ((or (listp spec) (vectorp spec)) spec)
                             (t (nl-ndarray--error "bad index %S" spec)))))
             (mapcar (lambda (i) (nl-ndarray--index i n)) data)))))

(defun nl-ndarray--selection (shape specs)
  "Return (OUT-SHAPE BASE OFFSETS) of the elements SPECS select of SHAPE."
  (if (and (= (length specs) 1)
           (nl-ndarray-p (car specs))
           (eq (nl-ndarray-type (car specs)) 'bool)
           (/= (nl-ndarray-rank (car specs)) 1))
      ;; A mask over the leading axes.
      (let* ((mask (car specs))
             (rank (nl-ndarray-rank mask))
             (rest (nthcdr rank shape))
             (inner (nl-ndarray--product rest)))
        (unless (and (<= rank (length shape))
                     (equal (nl-ndarray-shape mask) (cl-subseq shape 0 rank)))
          (nl-ndarray--error "mask of shape %S for shape %S"
                             (nl-ndarray-shape mask) shape))
        (let ((hits (vconcat (mapcar (lambda (i) (* i inner))
                                     (nl-ndarray--true-positions
                                      (nl-ndarray-data mask))))))
          (list (cons (length hits) rest) 0
                (cons hits (cl-mapcar #'nl-ndarray--axis-offsets
                                      rest (nl-ndarray--strides rest))))))
    (when (> (length specs) (length shape))
      (nl-ndarray--error "%d indices for shape %S" (length specs) shape))
    (let ((strides (nl-ndarray--strides shape))
          (base 0)
          out-shape offsets)
      (dolist (n shape)
        (let ((spec (if specs (pop specs) :all))
              (s (pop strides)))
          (if (integerp spec)
              (setq base (+ base (* s (nl-ndarray--index spec n))))
            (let ((v (vconcat (nl-ndarray--spec spec n))))
              (dotimes (i (length v))
                (aset v i (* s (aref v i))))
              (push (length v) out-shape)
              (push v offsets)))))
      (list (nreverse out-shape) base (nreverse offsets)))))

(defun nl-ndarray-index (a &rest specs)
  "Return the part of array A that SPECS select, one per leading axis.
A spec is an integer (which drops the axis), :all, a range made by
`nl-ndarray-range', a list of integers, or a mask of t and :false.
Lists and masks select along their own axis, independently."
  (let ((sel (nl-ndarray--selection (nl-ndarray-shape a) specs)))
    (nl-ndarray--select a (nth 2 sel) (nth 1 sel) (nth 0 sel))))

(defun nl-ndarray-set! (a value &rest specs)
  "Write VALUE, broadcast, to the part of A that SPECS select; return A."
  (let* ((sel (nl-ndarray--selection (nl-ndarray-shape a) specs))
         (index (nl-ndarray--offsets (nth 2 sel) (nth 1 sel)))
         (value (nl-ndarray-asarray value))
         (vals (nl-ndarray--broadcast-data value (nth 0 sel)))
         (vals (cond ((not (eq (nl-ndarray-type value) (nl-ndarray-type a)))
                        (nl-ndarray--cast-data vals (nl-ndarray-type a)))
                       ((eq vals (nl-ndarray-data a)) (copy-sequence vals))
                       (t vals)))
         (data (nl-ndarray-data a)))
    (dotimes (i (length index))
      (aset data (aref index i) (aref vals i)))
    a))

(cl-defun nl-ndarray-take (a indices &key axis)
  "Return the elements of A at INDICES along AXIS.
Without AXIS the flattened array is indexed.  The shape of INDICES
takes the place of the axis."
  (let* ((a (nl-ndarray-asarray a))
         (indices (nl-ndarray-asarray
                   indices (and (not (nl-ndarray-p indices)) 'int)))
         (a (if axis a (nl-ndarray-ravel a)))
         (axis (nl-ndarray--axis (or axis 0) (nl-ndarray-rank a)))
         (shape (nl-ndarray-shape a))
         (n (nth axis shape))
         (list (mapcar (lambda (i) (nl-ndarray--index i n))
                       (nl-ndarray-data indices)))
         (out (nl-ndarray--take-axis a axis list)))
    (nl-ndarray-reshape
     out (nl-ndarray--replace-nth shape axis (nl-ndarray-shape indices)))))

(defun nl-ndarray-nonzero (a)
  "Return one int array per axis of A with the indices of nonzero elements."
  (let* ((a (nl-ndarray-asarray a))
         (data (nl-ndarray-data a))
         (positions nil)
         (i (length data)))
    (when (null (nl-ndarray-shape a))
      (nl-ndarray--error "nonzero: rank 0"))
    (while (> i 0)
      (setq i (1- i))
      (when (nl-ndarray--truth (aref data i))
        (push i positions)))
    (cl-mapcar (lambda (d s)
                 (let ((v (vconcat (mapcar (lambda (p) (% (/ p s) d)) positions))))
                   (nl-ndarray--make (list (length v)) 'int v)))
               (nl-ndarray-shape a)
               (nl-ndarray--strides (nl-ndarray-shape a)))))

(defun nl-ndarray-where (condition x y)
  "Return the elements of X where CONDITION is true, else of Y."
  (let* ((c (nl-ndarray-asarray condition))
         (x (nl-ndarray-asarray x))
         (y (nl-ndarray-asarray y))
         (shape (nl-ndarray-broadcast-shapes
                 (nl-ndarray-shape c) (nl-ndarray-shape x) (nl-ndarray-shape y)))
         (type (nl-ndarray-result-type (nl-ndarray-type x) (nl-ndarray-type y)))
         (cd (nl-ndarray--broadcast-data c shape))
         (xd (nl-ndarray--broadcast-data x shape))
         (yd (nl-ndarray--broadcast-data y shape))
         (n (nl-ndarray--product shape))
         (out (make-vector n 0)))
    (dotimes (i n)
      (aset out i (nl-ndarray--cast
                   (if (nl-ndarray--truth (aref cd i)) (aref xd i) (aref yd i))
                   type)))
    (nl-ndarray--make shape type out)))

;;;; Printing

(defun nl-ndarray--number-parts (x sci)
  "Return (INTEGER-PART . FRACTION) of the printed form of float X.
Use the exponent form when SCI is non-nil."
  (cond ((isnan x) (cons "nan" ""))
        ((= x 1.0e+INF) (cons "inf" ""))
        ((= x -1.0e+INF) (cons "-inf" ""))
        (sci (cons (format "%.8e" x) ""))
        (t (let* ((s (format "%.8f" x))
                  (dot (string-match "\\." s))
                  (end (length s)))
             (while (and (> end (1+ dot)) (= (aref s (1- end)) ?0))
               (setq end (1- end)))
             (cons (substring s 0 dot) (substring s dot end))))))

(defun nl-ndarray--formatter (vals type)
  "Return a function that prints the elements VALS of TYPE aligned."
  (cond
   ((eq type 'bool)
    (lambda (x) (if (eq x t) "     t" ":false")))
   ((eq type 'int)
    (let ((w 0))
      (dolist (x vals)
        (setq w (max w (length (number-to-string x)))))
      (lambda (x) (format (format "%%%ds" w) (number-to-string x)))))
   (t
    (let (low high sci (left 0) (right 0))
      (dolist (x vals)
        (unless (or (isnan x) (= (abs x) 1.0e+INF) (= x 0.0))
          (let ((m (abs x)))
            (setq low (if low (min low m) m)
                  high (if high (max high m) m)))))
      (setq sci (and high (or (>= high 1e8) (< low 1e-4) (> (/ high low) 1000.0))))
      (dolist (x vals)
        (let ((p (nl-ndarray--number-parts x sci)))
          (setq left (max left (length (car p)))
                right (max right (length (cdr p))))))
      (lambda (x)
        (let ((p (nl-ndarray--number-parts x sci)))
          (concat (make-string (- left (length (car p))) ?\s)
                  (car p) (cdr p)
                  (make-string (- right (length (cdr p))) ?\s))))))))

(cl-defun nl-ndarray-to-string (a &key (threshold 1000) (edgeitems 3))
  "Return A printed much as NumPy does.
Arrays of more than THRESHOLD elements show EDGEITEMS at each end of
every axis."
  (let* ((shape (nl-ndarray-shape a))
         (data (nl-ndarray-data a))
         (summary (> (length data) threshold))
         (vals nil))
    (cl-labels
        ((indices (n)
           (cond ((= n 0) nil)
                 ((and summary (> n (* 2 edgeitems)))
                  (append (and (> edgeitems 0) (number-sequence 0 (1- edgeitems)))
                          (list nil)
                          (and (> edgeitems 0) (number-sequence (- n edgeitems) (1- n)))))
                 (t (number-sequence 0 (1- n)))))
         (collect (dims strides offset)
           (if (null dims)
               (push (aref data offset) vals)
             (dolist (i (indices (car dims)))
               (when i
                 (collect (cdr dims) (cdr strides) (+ offset (* i (car strides))))))))
         (show (dims strides offset depth fmt)
           (if (null dims)
               (funcall fmt (aref data offset))
             (let ((parts (mapcar
                           (lambda (i)
                             (if i
                                 (show (cdr dims) (cdr strides)
                                       (+ offset (* i (car strides)))
                                       (1+ depth) fmt)
                               "..."))
                           (indices (car dims))))
                   (sep (if (cdr dims)
                            (concat (make-string (length (cdr dims)) ?\n)
                                    (make-string (1+ depth) ?\s))
                          " ")))
               (concat "[" (mapconcat #'identity parts sep) "]")))))
      (let ((strides (nl-ndarray--strides shape)))
        (collect shape strides 0)
        (show shape strides 0 0
              (nl-ndarray--formatter vals (nl-ndarray-type a)))))))

(provide 'nl-ndarray)
;;; nl-ndarray.el ends here
