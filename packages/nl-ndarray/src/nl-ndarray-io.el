;;; nl-ndarray-io.el --- .npy files, text files, frames -*- lexical-binding: t; -*-

;;; Commentary:

;; The .npy format holds float64, int64 and bool arrays of either byte order,
;; in C or Fortran order.  The frame functions need nl-dataframe, which the
;; caller loads; this file does not require it.

;;; Code:

(require 'nl-ndarray)

(declare-function nl-dataframe-make "nl-dataframe" (&rest args))
(declare-function nl-dataframe-column "nl-dataframe" (frame name))
(declare-function nl-dataframe-names "nl-dataframe" (frame))

;;;; The elements as bytes

;; Some runtimes may lack frexp and ldexp.

(defun nl-ndarray--frexp (x)
  "Return (M . E) with X = M * 2^E and 0.5 <= M < 1, for a finite X above 0."
  (if (fboundp 'frexp)
      (frexp x)
    (let ((e 0))
      (while (>= x 1.0) (setq x (/ x 2.0) e (1+ e)))
      (while (< x 0.5) (setq x (* x 2.0) e (1- e)))
      (cons x e))))

(defun nl-ndarray--ldexp (x e)
  "Return X * 2^E."
  (if (fboundp 'ldexp)
      (ldexp x e)
    ;; In two steps: 2^E alone may be out of range.
    (let ((half (/ e 2)))
      (* x (expt 2.0 half) (expt 2.0 (- e half))))))

(defun nl-ndarray--float-bits (x)
  "Return the 64 bits of the IEEE double X as an int."
  (let ((sign (if (= (aref (format "%f" x) 0) ?-) #x8000000000000000 0)))
    (cond ((isnan x) (logior sign #x7ff8000000000000))
          ((= x 0.0) sign)
          ((= (abs x) 1.0e+INF) (logior sign #x7ff0000000000000))
          (t (let* ((parts (nl-ndarray--frexp (abs x)))
                    (mantissa (car parts))
                    (exponent (cdr parts))
                    (biased (+ exponent 1022)))
               (if (> biased 0)
                   (logior sign (ash biased 52)
                           (- (truncate (* mantissa 9007199254740992.0))
                              #x10000000000000))
                 ;; A subnormal: a multiple of 2^-1074.
                 (logior sign (truncate
                               (nl-ndarray--ldexp mantissa (+ exponent 1074))))))))))

(defun nl-ndarray--bits-float (bits)
  "Return the IEEE double of the 64 BITS."
  (let* ((negative (/= 0 (logand bits #x8000000000000000)))
         (exponent (logand (ash bits -52) #x7ff))
         (fraction (logand bits #xfffffffffffff))
         (x (cond ((= exponent #x7ff) (if (= fraction 0) 1.0e+INF 0.0e+NaN))
                  ((= exponent 0) (nl-ndarray--ldexp (float fraction) -1074))
                  (t (nl-ndarray--ldexp (float (logior fraction #x10000000000000))
                                        (- exponent 1075))))))
    (if negative (- x) x)))

(defun nl-ndarray--insert-element (x type big)
  "Insert the bytes of element X of TYPE, big-endian when BIG."
  (if (eq type 'bool)
      (insert (unibyte-string (if (eq x t) 1 0)))
    (let ((bits (if (eq type 'float)
                    (nl-ndarray--float-bits x)
                  (unless (and (>= x -9223372036854775808) (<= x 9223372036854775807))
                    (nl-ndarray--error "%d does not fit int64" x))
                  (logand x #xffffffffffffffff)))
          (bytes nil))
      (dotimes (i 8)
        (push (logand (ash bits (* -8 i)) 255) bytes))
      (insert (apply #'unibyte-string (if big bytes (nreverse bytes)))))))

(defun nl-ndarray--element (string at type big)
  "Return the element of TYPE that starts at position AT of STRING."
  (if (eq type 'bool)
      (if (= (aref string at) 0) :false t)
    (let ((bits 0))
      (dotimes (i 8)
        (setq bits (logior (ash bits 8)
                           (aref string (+ at (if big i (- 7 i)))))))
      (cond ((eq type 'float) (nl-ndarray--bits-float bits))
            ((>= bits #x8000000000000000) (- bits #x10000000000000000))
            (t bits)))))

(defun nl-ndarray--swap-order (data shape)
  "Return the column-major vector DATA of SHAPE in row-major order."
  (let ((stride 1)
        offsets)
    (dolist (d shape)
      (push (nl-ndarray--axis-offsets d stride) offsets)
      (setq stride (* stride d)))
    (nl-ndarray--gather data (nreverse offsets) 0)))

;;;; .npy

(cl-defun nl-ndarray-to-npy-string (a &key fortran-order big-endian)
  "Return the bytes of the .npy file that holds array A."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a))
         (type (nl-ndarray-type a))
         (data (nl-ndarray-data a))
         ;; Where the two orders agree, NumPy says C.
         (fortran (and fortran-order
                       (> (cl-count-if (lambda (d) (> d 1)) shape) 1)
                       (not (memq 0 shape))))
         (header
          (format "{'descr': '%s', 'fortran_order': %s, 'shape': (%s), }"
                  (cond ((eq type 'bool) "|b1")
                        (t (concat (if big-endian ">" "<") (if (eq type 'float) "f8" "i8"))))
                  (if fortran "True" "False")
                  (if (= (length shape) 1)
                      (format "%d," (car shape))
                    (mapconcat #'number-to-string shape ", ")))))
    ;; NumPy leaves room for the growing axis to reach 21 digits.
    (when shape
      (setq header (concat header
                           (make-string (- 21 (length (number-to-string
                                                       (if fortran (car (last shape))
                                                         (car shape)))))
                                        ?\s))))
    (setq header (concat header (make-string (- 63 (% (+ 10 (length header)) 64)) ?\s) "\n"))
    (when fortran
      ;; Column-major order of A is row-major order of its transpose.
      (let ((strides (nl-ndarray--strides shape)))
        (setq data (nl-ndarray--gather
                    data (nreverse (cl-mapcar #'nl-ndarray--axis-offsets shape strides))
                    0))))
    (with-temp-buffer
      (set-buffer-multibyte nil)
      (insert (unibyte-string #x93 ?N ?U ?M ?P ?Y 1 0
                              (logand (length header) 255) (ash (length header) -8)))
      (insert header)
      (dotimes (i (length data))
        (nl-ndarray--insert-element (aref data i) type big-endian))
      (buffer-string))))

(defun nl-ndarray-from-npy-string (bytes)
  "Return the array held by BYTES, the content of a .npy file."
  (unless (and (>= (length bytes) 10)
               (= (aref bytes 0) #x93)
               (equal (substring bytes 1 6) "NUMPY")
               (memq (aref bytes 6) '(1 2 3)))
    (nl-ndarray--error "not a .npy file"))
  (let* ((start (if (= (aref bytes 6) 1) 10 12))
         (size (+ (aref bytes 8) (ash (aref bytes 9) 8)
                  (if (= start 12)
                      (+ (ash (aref bytes 10) 16) (ash (aref bytes 11) 24))
                    0)))
         (end (+ start size)))
    (when (> end (length bytes)) (nl-ndarray--error "the .npy header is cut off"))
    (let ((header (substring bytes start end))
          order type width fortran shape)
      (unless (string-match "'descr': *'\\([<>|=]\\)\\([a-zA-Z]\\)\\([0-9]+\\)'" header)
        (nl-ndarray--error "the .npy header has no plain type"))
      (setq order (match-string 1 header)
            width (string-to-number (match-string 3 header))
            type (cdr (assoc (concat (match-string 2 header) (match-string 3 header))
                             '(("f8" . float) ("i8" . int) ("b1" . bool)))))
      (unless type (nl-ndarray--error "unsupported element type in the .npy file"))
      (unless (string-match "'fortran_order': *\\(True\\|False\\)" header)
        (nl-ndarray--error "the .npy header has no order"))
      (setq fortran (equal (match-string 1 header) "True"))
      (unless (string-match "'shape': *(\\([0-9, L]*\\))" header)
        (nl-ndarray--error "the .npy header has no shape"))
      (setq shape (mapcar #'string-to-number
                          (split-string (match-string 1 header) "[, L]+" t)))
      (let* ((n (nl-ndarray--product shape)))
        (when (> (+ end (* n width)) (length bytes))
          (nl-ndarray--error "the .npy data is cut off"))
        (let ((data (make-vector n 0))
              (big (equal order ">")))
          (dotimes (i n)
            (aset data i (nl-ndarray--element bytes (+ end (* i width)) type big)))
          (nl-ndarray--make shape type
                            (if fortran (nl-ndarray--swap-order data shape) data)))))))

(defun nl-ndarray--read-bytes (file)
  "Return the bytes of FILE as a unibyte string."
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (insert-file-contents-literally file)
    (buffer-string)))

(defun nl-ndarray-load-npy (file)
  "Return the array in the .npy FILE."
  (nl-ndarray-from-npy-string (nl-ndarray--read-bytes file)))

(cl-defun nl-ndarray-save-npy (file a &rest keys)
  "Write array A to the .npy FILE; KEYS as `nl-ndarray-to-npy-string'."
  (let ((bytes (apply #'nl-ndarray-to-npy-string a keys))
        (coding-system-for-write 'no-conversion))
    (write-region bytes nil file nil 'silent)
    file))

;;;; Text

(defun nl-ndarray--element-text (x)
  "Return the element X as text that reads back to the same value."
  (cond ((eq x t) "1")
        ((eq x :false) "0")
        ((integerp x) (number-to-string x))
        ((isnan x) "nan")
        ((= x 1.0e+INF) "inf")
        ((= x -1.0e+INF) "-inf")
        (t (number-to-string x))))

(cl-defun nl-ndarray-save-text (file a &key (delimiter " "))
  "Write array A of at most two axes to FILE, one row a line."
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a))
         (data (nl-ndarray-data a)))
    (unless (memq (length shape) '(1 2))
      (nl-ndarray--error "save-text needs one or two axes, not %S" shape))
    (let ((rows (car shape))
          (columns (if (cdr shape) (nth 1 shape) 1))
          (coding-system-for-write 'utf-8-unix))
      (with-temp-buffer
        (dotimes (i rows)
          (dotimes (j columns)
            (when (> j 0) (insert delimiter))
            (insert (nl-ndarray--element-text (aref data (+ (* i columns) j)))))
          (insert "\n"))
        (write-region (point-min) (point-max) file nil 'silent))
      file)))

(defun nl-ndarray--parse-number (text type)
  "Return the number written as TEXT, of TYPE."
  (let ((s (downcase text)))
    (cond ((string-match "\\`[-+]?[0-9]+\\'" s)
           (nl-ndarray--cast (string-to-number s) type))
          ((string-match
            "\\`[-+]?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:e[-+]?[0-9]+\\)?\\'" s)
           ;; "1." and ".5" and "1e5" are floats here, whatever the reader thinks.
           (let* ((e (string-match "e" s))
                  (mantissa (if e (substring s 0 e) s))
                  (exponent (if e (substring s e) "")))
             (setq mantissa (replace-regexp-in-string "\\`\\([-+]?\\)\\." "\\10." mantissa))
             (setq mantissa (replace-regexp-in-string "\\.\\'" ".0" mantissa))
             (unless (string-match "\\." mantissa)
               (setq mantissa (concat mantissa ".0")))
             (nl-ndarray--cast (float (string-to-number (concat mantissa exponent))) type)))
          ((string-match "\\`\\([-+]?\\)\\(?:inf\\|infinity\\)\\'" s)
           (nl-ndarray--cast (if (equal (match-string 1 s) "-") -1.0e+INF 1.0e+INF) type))
          ((string-match "\\`[-+]?nan\\'" s) (nl-ndarray--cast 0.0e+NaN type))
          (t (nl-ndarray--error "not a number: %S" text)))))

(cl-defun nl-ndarray-load-text (file &key delimiter (skip-rows 0) (type 'float))
  "Return the numbers of the text FILE, one row a line.
Fields are separated by DELIMITER, or by blanks when nil.  Empty lines and
what follows # are left out.  As in NumPy, one row or one column gives an
array of one axis, one number an array of none."
  (let ((lines (with-temp-buffer
                 (let ((coding-system-for-read 'utf-8))
                   (insert-file-contents file))
                 (split-string (buffer-string) "\n")))
        (rows nil)
        (width nil))
    (dolist (line (nthcdr skip-rows lines))
      (let* ((line (replace-regexp-in-string "[#\r].*\\'" "" line))
             (fields (if (string-match "\\`[ \t]*\\'" line)
                         nil
                       (if delimiter
                           (mapcar (lambda (f)
                                     (replace-regexp-in-string "\\`[ \t]+\\|[ \t]+\\'" "" f))
                                   (split-string line (regexp-quote delimiter)))
                         (split-string line "[ \t]+" t)))))
        (when fields
          (if width
              (unless (= width (length fields))
                (nl-ndarray--error "load-text: rows of %d and %d fields"
                                   width (length fields)))
            (setq width (length fields)))
          (push (mapcar (lambda (f) (nl-ndarray--parse-number f type)) fields) rows))))
    (let* ((rows (nreverse rows))
           (shape (delq 1 (list (length rows) (or width 0))))
           (data (make-vector (* (length rows) (or width 0)) 0))
           (k 0))
      (dolist (row rows)
        (dolist (x row)
          (aset data k x)
          (setq k (1+ k))))
      (nl-ndarray--make (if rows shape (list 0)) type data))))

;;;; Frames of nl-dataframe

(defun nl-ndarray--need-frames ()
  "Signal an error unless nl-dataframe is loaded."
  (unless (featurep 'nl-dataframe)
    (nl-ndarray--error "load nl-dataframe first")))

(defun nl-ndarray--column-values (frame name)
  "Return (TYPE VECTOR) of column NAME of FRAME; a missing value is nan."
  (let* ((column (vconcat (nl-dataframe-column frame name)))
         (type nil)
         (missing nil))
    (dotimes (i (length column))
      (let ((x (aref column i)))
        (if (null x)
            (setq missing t)
          (unless (or (numberp x) (eq x t) (eq x :false))
            (nl-ndarray--error "column %s holds %S, not a number" name x))
          (let ((s (nl-ndarray--scalar-type x)))
            (setq type (if type (nl-ndarray-result-type type s) s))))))
    (when (or missing (null type))
      (setq type 'float)
      (dotimes (i (length column))
        (unless (aref column i) (aset column i 0.0e+NaN))))
    (list type column)))

(defun nl-ndarray-from-column (frame name)
  "Return column NAME of FRAME as an array; a missing value becomes nan."
  (nl-ndarray--need-frames)
  (let ((c (nl-ndarray--column-values frame name)))
    (nl-ndarray--make (list (length (nth 1 c))) (nth 0 c)
                      (nl-ndarray--cast-data (nth 1 c) (nth 0 c)))))

(defun nl-ndarray-from-frame (frame &optional names)
  "Return the columns NAMES of FRAME (default all) as a matrix, rows first."
  (nl-ndarray--need-frames)
  (let ((columns (mapcar (lambda (name) (nl-ndarray-from-column frame name))
                         (or names (nl-dataframe-names frame)))))
    (if columns
        (nl-ndarray-stack columns :axis 1)
      (nl-ndarray-zeros '(0 0)))))

(cl-defun nl-ndarray-to-column (a &key nan-missing)
  "Return the array A of one axis as a column vector.
With NAN-MISSING a nan becomes a missing value."
  (let ((a (nl-ndarray-asarray a)))
    (unless (= (nl-ndarray-rank a) 1)
      (nl-ndarray--error "to-column: shape %S" (nl-ndarray-shape a)))
    (let ((out (copy-sequence (nl-ndarray-data a))))
      (when nan-missing
        (dotimes (i (length out))
          (let ((x (aref out i)))
            (when (and (floatp x) (isnan x))
              (aset out i nil)))))
      out)))

(cl-defun nl-ndarray-to-frame (a names &key nan-missing)
  "Return a frame with the columns NAMES from the matrix A.
With NAN-MISSING a nan becomes a missing value."
  (nl-ndarray--need-frames)
  (let* ((a (nl-ndarray-asarray a))
         (shape (nl-ndarray-shape a))
         (args nil)
         (j 0))
    (unless (and (= (length shape) 2) (= (nth 1 shape) (length names)))
      (nl-ndarray--error "to-frame: %d names for shape %S" (length names) shape))
    (dolist (name names)
      (push name args)
      (push (nl-ndarray-to-column (nl-ndarray-index a :all j) :nan-missing nan-missing)
            args)
      (setq j (1+ j)))
    (apply #'nl-dataframe-make (nreverse args))))

(provide 'nl-ndarray-io)
;;; nl-ndarray-io.el ends here
