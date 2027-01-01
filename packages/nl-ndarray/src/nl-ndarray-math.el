;;; nl-ndarray-math.el --- elementwise functions and reductions -*- lexical-binding: t; -*-

;;; Commentary:

;; Elementwise functions broadcast their arguments.  A float exception gives
;; inf or nan, never an error.  A reduction over all axes returns a Lisp
;; value, one over some axes an array.

;;; Code:

(require 'nl-ndarray)

;;;; The two engines

(defun nl-ndarray--numeric (a)
  "Return array A with bool elements as ints."
  (if (eq (nl-ndarray-type a) 'bool)
      (nl-ndarray-astype a 'int)
    a))

(defmacro nl-ndarray--binary-loop (a b out-type x y expr)
  "Apply EXPR, with X and Y bound to elements, to arrays A and B.
The result has type OUT-TYPE.  Equal shapes and scalars have their own loops."
  ;; The long names keep the variables of EXPR visible.
  `(let* ((nl--a ,a)
          (nl--b ,b)
          (nl--sa (nl-ndarray-shape nl--a))
          (nl--sb (nl-ndarray-shape nl--b))
          (nl--da (nl-ndarray-data nl--a))
          (nl--db (nl-ndarray-data nl--b))
          nl--shape nl--n nl--out)
     (cond ((null nl--sb)
            (setq nl--shape (copy-sequence nl--sa) nl--n (length nl--da)
                  nl--out (make-vector nl--n 0))
            (let ((,y (aref nl--db 0)))
              (dotimes (nl--i nl--n)
                (let ((,x (aref nl--da nl--i)))
                  (aset nl--out nl--i ,expr)))))
           ((null nl--sa)
            (setq nl--shape (copy-sequence nl--sb) nl--n (length nl--db)
                  nl--out (make-vector nl--n 0))
            (let ((,x (aref nl--da 0)))
              (dotimes (nl--i nl--n)
                (let ((,y (aref nl--db nl--i)))
                  (aset nl--out nl--i ,expr)))))
           (t
            (if (equal nl--sa nl--sb)
                (setq nl--shape (copy-sequence nl--sa))
              (setq nl--shape (nl-ndarray-broadcast-shapes nl--sa nl--sb)
                    nl--da (nl-ndarray--broadcast-data nl--a nl--shape)
                    nl--db (nl-ndarray--broadcast-data nl--b nl--shape)))
            (setq nl--n (nl-ndarray--product nl--shape)
                  nl--out (make-vector nl--n 0))
            (dotimes (nl--i nl--n)
              (let ((,x (aref nl--da nl--i))
                    (,y (aref nl--db nl--i)))
                (aset nl--out nl--i ,expr)))))
     (nl-ndarray--make nl--shape ,out-type nl--out)))

(defmacro nl-ndarray--unary-loop (a out-type x expr)
  "Apply EXPR, with X bound to each element, to array A."
  `(let* ((nl--a ,a)
          (nl--da (nl-ndarray-data nl--a))
          (nl--n (length nl--da))
          (nl--out (make-vector nl--n 0)))
     (dotimes (nl--i nl--n)
       (let ((,x (aref nl--da nl--i)))
         (aset nl--out nl--i ,expr)))
     (nl-ndarray--make (copy-sequence (nl-ndarray-shape nl--a)) ,out-type nl--out)))

;;;; Arithmetic

(defun nl-ndarray--operands (a b)
  "Return (A B TYPE): A and B as numeric arrays and their result type."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a)))
        (b (nl-ndarray--numeric (nl-ndarray-asarray b))))
    (list a b (nl-ndarray-result-type (nl-ndarray-type a) (nl-ndarray-type b)))))

(defun nl-ndarray--both-bool (a b)
  "Return non-nil when the arrays A and B hold bools."
  (and (eq (nl-ndarray-type a) 'bool) (eq (nl-ndarray-type b) 'bool)))

(defun nl-ndarray-add (a b)
  "Return A + B; on two bool arrays, the logical or."
  (let ((a (nl-ndarray-asarray a))
        (b (nl-ndarray-asarray b)))
    (if (nl-ndarray--both-bool a b)
        (nl-ndarray-logical-or a b)
      (let ((o (nl-ndarray--operands a b)))
        (if (eq (nth 2 o) 'float)
            (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y (+ x y))
          (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y (+ x y)))))))

(defun nl-ndarray-sub (a b)
  "Return A - B."
  (let ((a (nl-ndarray-asarray a))
        (b (nl-ndarray-asarray b)))
    (when (nl-ndarray--both-bool a b)
      (nl-ndarray--error "subtraction of bool arrays; use logical-xor"))
    (let ((o (nl-ndarray--operands a b)))
      (if (eq (nth 2 o) 'float)
          (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y (- (float x) y))
        (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y (- x y))))))

(defun nl-ndarray-mul (a b)
  "Return A * B elementwise; on two bool arrays, the logical and."
  (let ((a (nl-ndarray-asarray a))
        (b (nl-ndarray-asarray b)))
    (if (nl-ndarray--both-bool a b)
        (nl-ndarray-logical-and a b)
      (let ((o (nl-ndarray--operands a b)))
        (if (eq (nth 2 o) 'float)
            (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y (* x y))
          (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y (* x y)))))))

(defun nl-ndarray-div (a b)
  "Return A / B as floats."
  (let ((o (nl-ndarray--operands a b)))
    (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y (/ (float x) (float y)))))

;; The NeLisp runtime of 2026-12 takes X - Y * floor (X / Y) for `mod' of floats:
;; wrong for large quotients, an error for infinities.
(defconst nl-ndarray--mod-exact-p
  (equal (ignore-errors (mod 1e20 7.0)) 2.0)
  "Non-nil when this runtime computes `mod' of floats exactly.")

(defun nl-ndarray--positive-mod (x y)
  "Return the exact remainder of the finite floats X >= 0 and Y > 0."
  (if (and (< x 9007199254740992.0) (< y 9007199254740992.0)
           (= x (ffloor x)) (= y (ffloor y)))
      (float (mod (truncate x) (truncate y)))
    ;; Long division: every subtraction of Y times a power of 2 is exact.
    (let ((part y) (steps 0) (half (/ x 2.0)))
      (while (<= part half)
        (setq part (* part 2.0) steps (1+ steps)))
      (while (>= steps 0)
        (when (>= x part) (setq x (- x part)))
        (setq part (/ part 2.0) steps (1- steps)))
      x)))

(defun nl-ndarray--float-mod (x y)
  "Return the remainder of the floats X and Y with the sign of Y, as Python."
  (cond ((or (isnan x) (isnan y) (= y 0.0) (= (abs x) 1.0e+INF)) 0.0e+NaN)
        ((= (abs y) 1.0e+INF)
         (cond ((= x 0.0) (copysign 0.0 y))
               ((eq (< x 0) (< y 0)) x)
               (t y)))
        (t (let ((r (if nl-ndarray--mod-exact-p (mod x y)
                      (let ((m (nl-ndarray--positive-mod (abs x) (abs y))))
                        (when (< x 0) (setq m (- m)))
                        (if (and (/= m 0.0) (not (eq (< m 0) (< y 0))))
                            (+ m y)
                          m)))))
             (if (= r 0.0) (copysign 0.0 y) r)))))

(defun nl-ndarray--floor-div (x y)
  "Return the floor of X / Y of two floats, as Python does."
  (cond ((= y 0.0) (/ x y))
        ((or (isnan x) (isnan y) (= (abs x) 1.0e+INF)) 0.0e+NaN)
        ((= (abs y) 1.0e+INF)
         (if (or (= x 0.0) (eq (< x 0) (< y 0))) 0.0 -1.0))
        (t (let* ((q (/ (- x (nl-ndarray--float-mod x y)) y))
                  (f (ffloor q)))
             (if (> (- q f) 0.5) (+ f 1.0) f)))))

(defun nl-ndarray-floor-div (a b)
  "Return the floor of A / B.  An int divided by zero gives 0."
  (let ((o (nl-ndarray--operands a b)))
    (if (eq (nth 2 o) 'float)
        (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y
                                 (nl-ndarray--floor-div (float x) (float y)))
      (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y
                               (if (= y 0) 0 (floor x y))))))

(defun nl-ndarray-mod (a b)
  "Return the remainder of A by B with the sign of B, as Python does."
  (let ((o (nl-ndarray--operands a b)))
    (if (eq (nth 2 o) 'float)
        (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y
                                 (nl-ndarray--float-mod (float x) (float y)))
      (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y
                               (if (= y 0) 0 (mod x y))))))

(defun nl-ndarray-power (a b)
  "Return A to the power B; an int to a negative int power is an error."
  (let ((o (nl-ndarray--operands a b)))
    (if (eq (nth 2 o) 'float)
        (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y
                                 (expt (float x) (float y)))
      (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'int x y
                               (if (< y 0)
                                   (nl-ndarray--error "negative power of an int")
                                 (expt x y))))))

(defun nl-ndarray--extreme (a b greater)
  "Return the larger of A and B elementwise, the smaller unless GREATER.
A nan wins over every number."
  (let* ((a (nl-ndarray-asarray a))
         (b (nl-ndarray-asarray b))
         (type (nl-ndarray-result-type (nl-ndarray-type a) (nl-ndarray-type b)))
         (a (nl-ndarray-astype a type))
         (b (nl-ndarray-astype b type)))
    (cond
     ((eq type 'bool)
      (if greater (nl-ndarray-logical-or a b) (nl-ndarray-logical-and a b)))
     ((eq type 'float)
      (if greater
          (nl-ndarray--binary-loop a b type x y
                                   (cond ((isnan x) x) ((isnan y) y) ((< x y) y) (t x)))
        (nl-ndarray--binary-loop a b type x y
                                 (cond ((isnan x) x) ((isnan y) y) ((> x y) y) (t x)))))
     (greater (nl-ndarray--binary-loop a b type x y (if (< x y) y x)))
     (t (nl-ndarray--binary-loop a b type x y (if (> x y) y x))))))

(defun nl-ndarray-maximum (a b)
  "Return the elementwise maximum of A and B."
  (nl-ndarray--extreme a b t))

(defun nl-ndarray-minimum (a b)
  "Return the elementwise minimum of A and B."
  (nl-ndarray--extreme a b nil))

(defun nl-ndarray-clip (a low high)
  "Return A limited to LOW and HIGH; a nil bound is none."
  (let ((out (nl-ndarray-copy (nl-ndarray-asarray a))))
    (when low (setq out (nl-ndarray-maximum out low)))
    (when high (setq out (nl-ndarray-minimum out high)))
    out))

(defun nl-ndarray-arctan2 (y x)
  "Return the angle of the points X, Y."
  (let ((o (nl-ndarray--operands y x)))
    (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float p q
                             (atan (float p) (float q)))))

(defun nl-ndarray--hypot (x y)
  "Return the length of the vector of the floats X and Y without overflow."
  (let ((x (abs x))
        (y (abs y)))
    (cond ((or (= x 1.0e+INF) (= y 1.0e+INF)) 1.0e+INF)
          ((or (isnan x) (isnan y)) 0.0e+NaN)
          (t (let ((big (max x y))
                   (small (min x y)))
               (if (= big 0.0)
                   0.0
                 (let ((r (/ small big)))
                   (* big (sqrt (+ 1.0 (* r r)))))))))))

(defun nl-ndarray-hypot (a b)
  "Return sqrt(A^2 + B^2)."
  (let ((o (nl-ndarray--operands a b)))
    (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'float x y
                             (nl-ndarray--hypot (float x) (float y)))))

;;;; Comparison and logic

(defmacro nl-ndarray--defcompare (name x y expr doc)
  "Define the comparison NAME of documentation DOC as EXPR of X and Y."
  (declare (indent 1))
  `(defun ,name (a b)
     ,doc
     (let ((o (nl-ndarray--operands a b)))
       (nl-ndarray--binary-loop (nth 0 o) (nth 1 o) 'bool ,x ,y
                                (if ,expr t :false)))))

(nl-ndarray--defcompare nl-ndarray-equal-to x y (= x y) "Return A == B.")
(nl-ndarray--defcompare nl-ndarray-not-equal x y (not (= x y)) "Return A != B.")
(nl-ndarray--defcompare nl-ndarray-less x y (< x y) "Return A < B.")
(nl-ndarray--defcompare nl-ndarray-less-equal x y (<= x y) "Return A <= B.")
(nl-ndarray--defcompare nl-ndarray-greater x y (> x y) "Return A > B.")
(nl-ndarray--defcompare nl-ndarray-greater-equal x y (>= x y) "Return A >= B.")

(defmacro nl-ndarray--deflogic (name x y expr doc)
  "Define the logical function NAME of documentation DOC as EXPR of X and Y."
  (declare (indent 1))
  `(defun ,name (a b)
     ,doc
     (nl-ndarray--binary-loop (nl-ndarray-asarray a) (nl-ndarray-asarray b) 'bool p q
                              (let ((,x (nl-ndarray--truth p))
                                    (,y (nl-ndarray--truth q)))
                                (if ,expr t :false)))))

(nl-ndarray--deflogic nl-ndarray-logical-and x y (and x y) "Return A and B.")
(nl-ndarray--deflogic nl-ndarray-logical-or x y (or x y) "Return A or B.")
(nl-ndarray--deflogic nl-ndarray-logical-xor x y (not (eq (not x) (not y)))
  "Return A xor B.")

(defun nl-ndarray-logical-not (a)
  "Return not A."
  (nl-ndarray--unary-loop (nl-ndarray-asarray a) 'bool x
                          (if (nl-ndarray--truth x) :false t)))

(defun nl-ndarray-isnan (a)
  "Return where A is nan."
  (nl-ndarray--unary-loop (nl-ndarray-asarray a) 'bool x
                          (if (and (floatp x) (isnan x)) t :false)))

(defun nl-ndarray-isinf (a)
  "Return where A is inf or -inf."
  (nl-ndarray--unary-loop (nl-ndarray-asarray a) 'bool x
                          (if (and (floatp x) (= (abs x) 1.0e+INF)) t :false)))

(defun nl-ndarray-isfinite (a)
  "Return where A is neither nan nor infinite."
  (nl-ndarray--unary-loop (nl-ndarray-asarray a) 'bool x
                          (if (and (floatp x) (or (isnan x) (= (abs x) 1.0e+INF)))
                              :false
                            t)))

(cl-defun nl-ndarray-isclose (a b &key (rtol 1e-5) (atol 1e-8) equal-nan)
  "Return where |A - B| <= ATOL + RTOL * |B|."
  (let ((o (nl-ndarray--operands a b)))
    (nl-ndarray--binary-loop
     (nth 0 o) (nth 1 o) 'bool x y
     (if (cond ((= x y) t)
               ((and (floatp x) (isnan x)) (and equal-nan (floatp y) (isnan y)))
               ((and (floatp y) (= (abs y) 1.0e+INF)) nil)
               (t (<= (abs (- x y)) (+ atol (* rtol (abs y))))))
         t
       :false))))

(defun nl-ndarray-allclose (a b &rest keys)
  "Return non-nil when all elements of A and B are close; KEYS as `isclose'."
  (not (cl-position :false (nl-ndarray-data (apply #'nl-ndarray-isclose a b keys)))))

(defun nl-ndarray-map (function &rest arrays)
  "Return FUNCTION applied to the elements of the broadcast ARRAYS.
The type of the result is the one that holds every value returned."
  (unless arrays (nl-ndarray--error "map: no arrays"))
  (let* ((arrays (mapcar #'nl-ndarray-asarray arrays))
         (shape (apply #'nl-ndarray-broadcast-shapes
                       (mapcar #'nl-ndarray-shape arrays)))
         (datas (mapcar (lambda (a) (nl-ndarray--broadcast-data a shape)) arrays))
         (n (nl-ndarray--product shape))
         (out (make-vector n 0))
         type)
    (dotimes (i n)
      (let* ((v (apply function (mapcar (lambda (d) (aref d i)) datas)))
             (s (nl-ndarray--scalar-type v)))
        (setq type (if type (nl-ndarray-result-type type s) s))
        (aset out i v)))
    (setq type (or type 'float))
    (nl-ndarray--make shape type (nl-ndarray--cast-data out type))))

;;;; Functions of one array

(defmacro nl-ndarray--deffloat (name x expr doc)
  "Define NAME of documentation DOC as the float EXPR of the float X."
  (declare (indent 1))
  `(defun ,name (a)
     ,doc
     (nl-ndarray--unary-loop (nl-ndarray-asarray a) 'float v
                             (let ((,x (nl-ndarray--cast v 'float)))
                               ,expr))))

(defun nl-ndarray--log1p (x)
  "Return log(1 + X) accurate near zero."
  (let ((y (+ 1.0 x)))
    (cond ((= y 1.0) x)
          ((= y 1.0e+INF) y)
          ((<= x -1.0) (log y))
          (t (* (log y) (/ x (- y 1.0)))))))

(defun nl-ndarray--expm1 (x)
  "Return exp(X) - 1 accurate near zero."
  (let ((y (exp x)))
    (cond ((= y 1.0) x)
          ((= y 1.0e+INF) y)
          ((= (- y 1.0) -1.0) -1.0)
          (t (* (- y 1.0) (/ x (log y)))))))

(defun nl-ndarray--sinh (x)
  "Return the hyperbolic sine of X."
  (cond ((> x 36.0) (exp (- x (log 2.0))))
        ((< x -36.0) (- (exp (- (- x) (log 2.0)))))
        ((> (abs x) 1.0) (* 0.5 (- (exp x) (exp (- x)))))
        ;; Near zero the difference of the two cancels.
        (t (let ((e (nl-ndarray--expm1 x)))
             (* 0.5 (+ e (/ e (+ e 1.0))))))))

(defun nl-ndarray--cosh (x)
  "Return the hyperbolic cosine of X."
  (if (> (abs x) 36.0)
      (exp (- (abs x) (log 2.0)))
    (* 0.5 (+ (exp x) (exp (- x))))))

(defun nl-ndarray--tanh (x)
  "Return the hyperbolic tangent of X."
  (cond ((> x 22.0) 1.0)
        ((< x -22.0) -1.0)
        (t (let ((e (nl-ndarray--expm1 (* 2.0 x))))
             (/ e (+ e 2.0))))))

(nl-ndarray--deffloat nl-ndarray-sqrt x (sqrt x) "Return the square root of A.")
(nl-ndarray--deffloat nl-ndarray-exp x (exp x) "Return e to the power A.")
(nl-ndarray--deffloat nl-ndarray-expm1 x (nl-ndarray--expm1 x) "Return exp(A) - 1.")
(nl-ndarray--deffloat nl-ndarray-log x (log x) "Return the natural logarithm of A.")
(nl-ndarray--deffloat nl-ndarray-log2 x (/ (log x) (log 2.0)) "Return log base 2 of A.")
(nl-ndarray--deffloat nl-ndarray-log10 x (log x 10) "Return log base 10 of A.")
(nl-ndarray--deffloat nl-ndarray-log1p x (nl-ndarray--log1p x) "Return log(1 + A).")
(nl-ndarray--deffloat nl-ndarray-sin x (sin x) "Return the sine of A.")
(nl-ndarray--deffloat nl-ndarray-cos x (cos x) "Return the cosine of A.")
(nl-ndarray--deffloat nl-ndarray-tan x (tan x) "Return the tangent of A.")
(nl-ndarray--deffloat nl-ndarray-arcsin x (asin x) "Return the inverse sine of A.")
(nl-ndarray--deffloat nl-ndarray-arccos x (acos x) "Return the inverse cosine of A.")
(nl-ndarray--deffloat nl-ndarray-arctan x (atan x) "Return the inverse tangent of A.")
(nl-ndarray--deffloat nl-ndarray-sinh x (nl-ndarray--sinh x) "Return sinh of A.")
(nl-ndarray--deffloat nl-ndarray-cosh x (nl-ndarray--cosh x) "Return cosh of A.")
(nl-ndarray--deffloat nl-ndarray-tanh x (nl-ndarray--tanh x) "Return tanh of A.")

(defun nl-ndarray-negative (a)
  "Return -A."
  (let ((a (nl-ndarray-asarray a)))
    (when (eq (nl-ndarray-type a) 'bool)
      (nl-ndarray--error "negative of a bool array; use logical-not"))
    (if (eq (nl-ndarray-type a) 'float)
        (nl-ndarray--unary-loop a 'float x (* -1.0 x))
      (nl-ndarray--unary-loop a 'int x (- x)))))

(defun nl-ndarray-abs (a)
  "Return the absolute value of A."
  (let ((a (nl-ndarray-asarray a)))
    (if (eq (nl-ndarray-type a) 'bool)
        (nl-ndarray-copy a)
      (nl-ndarray--unary-loop a (nl-ndarray-type a) x (abs x)))))

(defun nl-ndarray-sign (a)
  "Return -1, 0 or 1 by the sign of A; nan stays nan."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (if (eq (nl-ndarray-type a) 'float)
        (nl-ndarray--unary-loop a 'float x
                                (cond ((isnan x) x) ((> x 0) 1.0) ((< x 0) -1.0) (t 0.0)))
      (nl-ndarray--unary-loop a 'int x (cond ((> x 0) 1) ((< x 0) -1) (t 0))))))

(defun nl-ndarray-square (a)
  "Return A * A."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (nl-ndarray--unary-loop a (nl-ndarray-type a) x (* x x))))

(defmacro nl-ndarray--defwhole (name function doc)
  "Define NAME of documentation DOC: FUNCTION of floats, ints unchanged."
  `(defun ,name (a)
     ,doc
     (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
       (if (eq (nl-ndarray-type a) 'float)
           (nl-ndarray--unary-loop a 'float x (,function x))
         (nl-ndarray-copy a)))))

(nl-ndarray--defwhole nl-ndarray-floor ffloor "Return A rounded down.")
(nl-ndarray--defwhole nl-ndarray-ceil fceiling "Return A rounded up.")
(nl-ndarray--defwhole nl-ndarray-trunc ftruncate "Return A rounded toward zero.")

(defun nl-ndarray--rint (x)
  "Return the float X rounded to an integral float, halves to even."
  (if (or (isnan x) (>= (abs x) 4503599627370496.0))
      x
    (let* ((f (ffloor x))
           (d (- x f))
           (r (cond ((< d 0.5) f)
                    ((> d 0.5) (+ f 1.0))
                    ((= 0.0 (nl-ndarray--float-mod f 2.0)) f)
                    (t (+ f 1.0)))))
      (if (and (= r 0.0) (< x 0)) -0.0 r))))

(defun nl-ndarray--round-int (x unit up)
  "Round the integer X to a multiple of UNIT.
Halves go away from zero when UP, else to the even multiple."
  (let* ((m (abs x))
         (q (/ m unit))
         (r2 (* 2 (% m unit))))
    (when (or (> r2 unit)
              (and (= r2 unit) (or up (= 1 (% q 2)))))
      (setq q (1+ q)))
    (* (if (< x 0) -1 1) q unit)))

(defun nl-ndarray-round (a &optional decimals)
  "Return A rounded to DECIMALS places, halves to even, as NumPy does."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a)))
        (d (or decimals 0)))
    (cond ((eq (nl-ndarray-type a) 'float)
           (let ((unit (float (expt 10 (abs d)))))
             (cond ((= d 0) (nl-ndarray--unary-loop a 'float x (nl-ndarray--rint x)))
                   ((> d 0) (nl-ndarray--unary-loop
                             a 'float x (/ (nl-ndarray--rint (* x unit)) unit)))
                   (t (nl-ndarray--unary-loop
                       a 'float x (* (nl-ndarray--rint (/ x unit)) unit))))))
          ((>= d 0) (nl-ndarray-copy a))
          (t (let ((unit (expt 10 (- d))))
               (nl-ndarray--unary-loop a 'int x (nl-ndarray--round-int x unit nil)))))))

(defun nl-ndarray--round-decimal (x decimals)
  "Round the float X to DECIMALS places, halves away from zero.
The digits rounded are those X prints with, so 2.675 gives 2.68."
  (if (or (isnan x) (= (abs x) 1.0e+INF) (= x 0.0))
      x
    (let* ((s (number-to-string (abs x)))
           (e (string-match "e" s))
           (mantissa (if e (substring s 0 e) s))
           (exponent (if e (string-to-number (substring s (1+ e))) 0))
           (dot (string-match "\\." mantissa))
           (digits (string-to-number
                    (if dot
                        (concat (substring mantissa 0 dot) (substring mantissa (1+ dot)))
                      mantissa))))
      (when dot
        (setq exponent (- exponent (- (length mantissa) dot 1))))
      (if (>= exponent (- decimals))
          x
        (let* ((unit (expt 10 (- (- decimals) exponent)))
               (q (/ (nl-ndarray--round-int digits unit t) unit))
               (r (float (string-to-number
                          (format "%de%d" q (- decimals))))))
          (if (< x 0) (- r) r))))))

(defun nl-ndarray-round-half-up (a &optional decimals)
  "Return A rounded to DECIMALS places, halves away from zero (accounting)."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a)))
        (d (or decimals 0)))
    (cond ((eq (nl-ndarray-type a) 'float)
           (nl-ndarray--unary-loop a 'float x (nl-ndarray--round-decimal x d)))
          ((>= d 0) (nl-ndarray-copy a))
          (t (let ((unit (expt 10 (- d))))
               (nl-ndarray--unary-loop a 'int x (nl-ndarray--round-int x unit t)))))))

;;;; Reductions

(defun nl-ndarray--lane (data start len)
  "Return LEN elements of the vector DATA from START."
  (let ((lane (make-vector len 0)))
    (dotimes (j len lane)
      (aset lane j (aref data (+ start j))))))

(defun nl-ndarray--lanes (a axes)
  "Return (KEPT-SHAPE LENGTH DATA) of A with the AXES moved last.
DATA holds the lanes of LENGTH elements one after another."
  (let* ((shape (nl-ndarray-shape a))
         (rank (length shape))
         (kept nil))
    (dotimes (i rank)
      (unless (memq i axes) (push i kept)))
    (setq kept (nreverse kept))
    (let ((kept-shape (mapcar (lambda (i) (nth i shape)) kept))
          (len (nl-ndarray--product (mapcar (lambda (i) (nth i shape)) axes))))
      (list kept-shape len
            (if (equal (append kept axes) (number-sequence 0 (1- rank)))
                (nl-ndarray-data a)
              (let ((offsets (vconcat (nl-ndarray--identity-offsets shape))))
                (nl-ndarray--gather (nl-ndarray-data a)
                                    (mapcar (lambda (i) (aref offsets i))
                                            (append kept axes))
                                    0)))))))

(defun nl-ndarray--reduce (a axis keepdims type function &optional need)
  "Reduce array A along AXIS with FUNCTION of a vector, giving TYPE.
AXIS is nil for all, a number or a list.  FUNCTION must not change its
argument.  With NEED, a lane of no elements is an error."
  (let* ((rank (nl-ndarray-rank a))
         (axes (sort (copy-sequence (nl-ndarray--axes axis rank)) #'<))
         (all (= (length axes) rank))
         (lanes (if all
                    (list nil (nl-ndarray-size a) (nl-ndarray-data a))
                  (nl-ndarray--lanes a axes)))
         (len (nth 1 lanes))
         (data (nth 2 lanes))
         (n (nl-ndarray--product (car lanes)))
         (out (make-vector n 0)))
    (when (and need (= len 0))
      (nl-ndarray--error "a reduction of no elements has no value"))
    (if all
        (aset out 0 (funcall function data))
      (dotimes (i n)
        (aset out i (funcall function (nl-ndarray--lane data (* i len) len)))))
    (cond (keepdims
           (let ((k -1))
             (nl-ndarray--make (mapcar (lambda (d) (setq k (1+ k)) (if (memq k axes) 1 d))
                                       (nl-ndarray-shape a))
                               type out)))
          (all (aref out 0))
          (t (nl-ndarray--make (car lanes) type out)))))

(defun nl-ndarray--sum-float (v)
  "Return the compensated sum of the numbers of vector V as a float."
  (let ((n (length v)))
    (if (>= n 10000)
        (nl-ndarray--sum-blocks v)
      (let ((s 0.0)
            (c 0.0)
            (i 0))
        (while (< i n)
          (let* ((x (aref v i))
                 (z (+ s x)))
            (setq c (+ c (if (>= (abs s) (abs x)) (+ (- s z) x) (+ (- x z) s)))
                  s z
                  i (1+ i))))
        ;; An infinity makes the compensation nan; the plain sum is right then.
        (let ((r (+ s c)))
          (if (isnan r) s r))))))

(defun nl-ndarray--sum-blocks (v)
  "Return the sum of the many numbers of vector V as a float.
Blocks of sixteen are added directly and the compensation (Kahan's) runs
over the blocks, which is several times faster than over every element."
  (let* ((n (length v))
         (end (- n (% n 16)))
         (s 0.0)
         (c 0.0)
         (i 0)
         y z)
    (while (< i end)
      (setq y (- (+ 0.0
                    (+ (aref v i) (aref v (+ i 1)) (aref v (+ i 2)) (aref v (+ i 3)))
                    (+ (aref v (+ i 4)) (aref v (+ i 5)) (aref v (+ i 6)) (aref v (+ i 7)))
                    (+ (aref v (+ i 8)) (aref v (+ i 9)) (aref v (+ i 10)) (aref v (+ i 11)))
                    (+ (aref v (+ i 12)) (aref v (+ i 13)) (aref v (+ i 14))
                       (aref v (+ i 15))))
                 c)
            z (+ s y)
            c (- (- z s) y)
            s z
            i (+ i 16)))
    (while (< i n)
      (setq y (- (aref v i) c)
            z (+ s y)
            c (- (- z s) y)
            s z
            i (1+ i)))
    ;; After an infinity the compensation is nan; add without it.
    (when (isnan s)
      (setq s 0.0 i 0)
      (while (< i n)
        (setq s (+ s (aref v i))
              i (1+ i))))
    s))

(defun nl-ndarray--sum-int (v)
  "Return the sum of the ints (or bools) of vector V."
  (let ((s 0))
    (dotimes (i (length v) s)
      (let ((x (aref v i)))
        (cond ((eq x t) (setq s (1+ s)))
              ((eq x :false))
              (t (setq s (+ s x))))))))

(defun nl-ndarray--product-of (v start)
  "Return START times the elements of V."
  (let ((p start))
    (dotimes (i (length v) p)
      (let ((x (aref v i)))
        (setq p (* p (cond ((eq x t) 1) ((eq x :false) 0) (t x))))))))

(defun nl-ndarray--mean (v)
  "Return the mean of V, nan when empty."
  (if (= (length v) 0)
      0.0e+NaN
    (/ (nl-ndarray--sum-float v) (length v))))

(defun nl-ndarray--var (v ddof)
  "Return the variance of V divided by its length less DDOF."
  (let* ((n (length v))
         (m (nl-ndarray--mean v))
         (squares (make-vector n 0.0)))
    (dotimes (i n)
      (let ((d (- (aref v i) m)))
        (aset squares i (* d d))))
    (/ (nl-ndarray--sum-float squares) (float (max 0 (- n ddof))))))

(defun nl-ndarray--argbest (v better)
  "Return the index of the element of V that BETTER prefers; nan wins."
  (let ((best 0)
        (i 1)
        (n (length v)))
    (while (< i n)
      (let ((x (aref v i))
            (b (aref v best)))
        (cond ((and (floatp b) (isnan b)) (setq i n))
              ((or (and (floatp x) (isnan x)) (funcall better x b))
               (setq best i i (1+ i)))
              (t (setq i (1+ i))))))
    best))

(defun nl-ndarray--min (v) (aref v (nl-ndarray--argbest v #'<)))
(defun nl-ndarray--max (v) (aref v (nl-ndarray--argbest v #'>)))

(cl-defun nl-ndarray-sum (a &key axis keepdims)
  "Return the sum of A along AXIS; 0 for no elements."
  (let ((a (nl-ndarray-asarray a)))
    (if (eq (nl-ndarray-type a) 'float)
        (nl-ndarray--reduce a axis keepdims 'float #'nl-ndarray--sum-float)
      (nl-ndarray--reduce a axis keepdims 'int #'nl-ndarray--sum-int))))

(cl-defun nl-ndarray-prod (a &key axis keepdims)
  "Return the product of A along AXIS; 1 for no elements."
  (let* ((a (nl-ndarray-asarray a))
         (float (eq (nl-ndarray-type a) 'float)))
    (nl-ndarray--reduce a axis keepdims (if float 'float 'int)
                        (lambda (v) (nl-ndarray--product-of v (if float 1.0 1))))))

(cl-defun nl-ndarray-mean (a &key axis keepdims)
  "Return the mean of A along AXIS; nan for no elements."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'float #'nl-ndarray--mean))

(cl-defun nl-ndarray-var (a &key axis keepdims (ddof 0))
  "Return the variance of A along AXIS with DDOF."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'float
                      (lambda (v) (nl-ndarray--var v ddof))))

(cl-defun nl-ndarray-std (a &key axis keepdims (ddof 0))
  "Return the standard deviation of A along AXIS with DDOF."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'float
                      (lambda (v) (sqrt (nl-ndarray--var v ddof)))))

(defun nl-ndarray--best (a axis keepdims better)
  "Reduce A along AXIS to the element BETTER prefers."
  (let* ((a (nl-ndarray-asarray a))
         (type (nl-ndarray-type a)))
    (if (eq type 'bool)
        (let ((r (nl-ndarray--best (nl-ndarray-astype a 'int) axis keepdims better)))
          (if (nl-ndarray-p r)
              (nl-ndarray-astype r 'bool)
            (nl-ndarray--cast r 'bool)))
      (nl-ndarray--reduce a axis keepdims type
                          (lambda (v) (aref v (nl-ndarray--argbest v better)))
                          t))))

(cl-defun nl-ndarray-min (a &key axis keepdims)
  "Return the smallest element of A along AXIS; nan wins."
  (nl-ndarray--best a axis keepdims #'<))

(cl-defun nl-ndarray-max (a &key axis keepdims)
  "Return the largest element of A along AXIS; nan wins."
  (nl-ndarray--best a axis keepdims #'>))

(cl-defun nl-ndarray-argmin (a &key axis keepdims)
  "Return the index of the first smallest element of A along AXIS."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'int
                      (lambda (v) (nl-ndarray--argbest v #'<)) t))

(cl-defun nl-ndarray-argmax (a &key axis keepdims)
  "Return the index of the first largest element of A along AXIS."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'int
                      (lambda (v) (nl-ndarray--argbest v #'>)) t))

(cl-defun nl-ndarray-any (a &key axis keepdims)
  "Return whether some element of A along AXIS is true."
  (nl-ndarray--reduce (nl-ndarray-asarray a) axis keepdims 'bool
                      (lambda (v)
                        (if (cl-some #'nl-ndarray--truth v) t :false))))

(cl-defun nl-ndarray-all (a &key axis keepdims)
  "Return whether every element of A along AXIS is true."
  (nl-ndarray--reduce (nl-ndarray-asarray a) axis keepdims 'bool
                      (lambda (v)
                        (if (cl-every #'nl-ndarray--truth v) t :false))))

;;;; Percentiles

(defun nl-ndarray--less (x y)
  "Order numbers X and Y with nan last."
  (cond ((and (floatp x) (isnan x)) nil)
        ((and (floatp y) (isnan y)) t)
        (t (< x y))))

(defun nl-ndarray--sorted (v)
  "Return a sorted copy of vector V, nan last."
  (vconcat (sort (append v nil) #'nl-ndarray--less)))

(defun nl-ndarray--quantile (sorted fraction)
  "Return the value at FRACTION of the SORTED vector, linear between two."
  (let ((n (length sorted)))
    (if (= n 0)
        0.0e+NaN
      (let ((last (aref sorted (1- n))))
        (if (and (floatp last) (isnan last))
            last
          (let* ((h (* fraction (1- n)))
                 (i (floor h))
                 (g (- h i))
                 (x (float (aref sorted i)))
                 (y (float (aref sorted (min (1+ i) (1- n))))))
            ;; From the nearer end, as NumPy's lerp does; so infinite
            ;; neighbours give nan here too.
            (if (< g 0.5)
                (+ x (* g (- y x)))
              (- y (* (- y x) (- 1 g))))))))))

(defun nl-ndarray--median (v)
  "Return the median of the numbers of vector V."
  (let* ((s (nl-ndarray--sorted v))
         (n (length s))
         (last (and (> n 0) (aref s (1- n)))))
    (cond ((= n 0) 0.0e+NaN)
          ((and (floatp last) (isnan last)) last)
          ((= 1 (% n 2)) (float (aref s (/ n 2))))
          (t (/ (+ (aref s (1- (/ n 2))) (aref s (/ n 2))) 2.0)))))

(cl-defun nl-ndarray-median (a &key axis keepdims)
  "Return the median of A along AXIS."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a))
                      axis keepdims 'float #'nl-ndarray--median))

(cl-defun nl-ndarray-percentile (a q &key axis keepdims)
  "Return percentile Q (0 to 100) of A along AXIS, linear between vals.
A list of percentiles gives a new first axis."
  (if (numberp q)
      (progn
        (unless (<= 0 q 100) (nl-ndarray--error "percentile %S is outside 0..100" q))
        (nl-ndarray--reduce
         (nl-ndarray--numeric (nl-ndarray-asarray a)) axis keepdims 'float
         (lambda (v)
           (nl-ndarray--quantile (nl-ndarray--sorted v) (/ q 100.0)))
         t))
    (nl-ndarray-stack
     (mapcar (lambda (one)
               (nl-ndarray-asarray
                (nl-ndarray-percentile a one :axis axis :keepdims keepdims)))
             (append q nil)))))

;;;; Variants that skip nan

(defun nl-ndarray--without-nan (v)
  "Return the elements of vector V that are not nan."
  (vconcat (cl-remove-if (lambda (x) (and (floatp x) (isnan x))) (append v nil))))

(defun nl-ndarray--nan-reduce (a axis keepdims function &optional int-function need)
  "Reduce A along AXIS with FUNCTION of the elements that are not nan.
INT-FUNCTION is used for ints and keeps their type."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (if (and int-function (eq (nl-ndarray-type a) 'int))
        (nl-ndarray--reduce a axis keepdims 'int int-function need)
      (nl-ndarray--reduce a axis keepdims 'float
                          (lambda (v) (funcall function (nl-ndarray--without-nan v)))
                          need))))

(cl-defun nl-ndarray-nansum (a &key axis keepdims)
  "Return the sum of A without its nans."
  (nl-ndarray--nan-reduce a axis keepdims #'nl-ndarray--sum-float #'nl-ndarray--sum-int))

(cl-defun nl-ndarray-nanprod (a &key axis keepdims)
  "Return the product of A without its nans."
  (nl-ndarray--nan-reduce a axis keepdims
                          (lambda (v) (nl-ndarray--product-of v 1.0))
                          (lambda (v) (nl-ndarray--product-of v 1))))

(cl-defun nl-ndarray-nanmean (a &key axis keepdims)
  "Return the mean of A without its nans."
  (nl-ndarray--nan-reduce a axis keepdims #'nl-ndarray--mean))

(cl-defun nl-ndarray-nanvar (a &key axis keepdims (ddof 0))
  "Return the variance of A without its nans."
  (nl-ndarray--nan-reduce a axis keepdims
                          (lambda (v)
                            (if (<= (length v) ddof) 0.0e+NaN
                              (nl-ndarray--var v ddof)))))

(cl-defun nl-ndarray-nanstd (a &key axis keepdims (ddof 0))
  "Return the standard deviation of A without its nans."
  (nl-ndarray--nan-reduce a axis keepdims
                          (lambda (v)
                            (if (<= (length v) ddof) 0.0e+NaN
                              (sqrt (nl-ndarray--var v ddof))))))

(defun nl-ndarray--nan-best (a axis keepdims better)
  "Reduce A along AXIS to what BETTER prefers among the numbers."
  (let* ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (nl-ndarray--reduce
     a axis keepdims (nl-ndarray-type a)
     (lambda (v)
       (let ((w (nl-ndarray--without-nan v)))
         (if (= (length w) 0)
             0.0e+NaN
           (aref w (nl-ndarray--argbest w better)))))
     t)))

(cl-defun nl-ndarray-nanmin (a &key axis keepdims)
  "Return the smallest number of A; nan when all are nan."
  (nl-ndarray--nan-best a axis keepdims #'<))

(cl-defun nl-ndarray-nanmax (a &key axis keepdims)
  "Return the largest number of A; nan when all are nan."
  (nl-ndarray--nan-best a axis keepdims #'>))

(defun nl-ndarray--nan-arg (v better)
  "Return the index in V of what BETTER prefers among the numbers."
  (let (best)
    (dotimes (i (length v))
      (let ((x (aref v i)))
        (unless (and (floatp x) (isnan x))
          (when (or (null best) (funcall better x (aref v best)))
            (setq best i)))))
    (or best (nl-ndarray--error "all elements are nan"))))

(cl-defun nl-ndarray-nanargmin (a &key axis keepdims)
  "Return the index of the smallest number of A."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a)) axis keepdims 'int
                      (lambda (v) (nl-ndarray--nan-arg v #'<)) t))

(cl-defun nl-ndarray-nanargmax (a &key axis keepdims)
  "Return the index of the largest number of A."
  (nl-ndarray--reduce (nl-ndarray--numeric (nl-ndarray-asarray a)) axis keepdims 'int
                      (lambda (v) (nl-ndarray--nan-arg v #'>)) t))

(cl-defun nl-ndarray-nanmedian (a &key axis keepdims)
  "Return the median of the numbers of A."
  (nl-ndarray--nan-reduce a axis keepdims #'nl-ndarray--median))

(cl-defun nl-ndarray-nanpercentile (a q &key axis keepdims)
  "Return percentile Q of the numbers of A."
  (unless (<= 0 q 100) (nl-ndarray--error "percentile %S is outside 0..100" q))
  (nl-ndarray--nan-reduce a axis keepdims
                          (lambda (v)
                            (nl-ndarray--quantile (nl-ndarray--sorted v) (/ q 100.0)))))

;;;; Along an axis, keeping or changing its length

(defun nl-ndarray--along (a axis length type function)
  "Return A with each lane along AXIS replaced by FUNCTION of it.
FUNCTION takes a fresh vector and returns one of LENGTH elements of TYPE.
AXIS nil works on the flattened array."
  (let* ((a (if axis a (nl-ndarray-ravel a)))
         (rank (nl-ndarray-rank a))
         (axis (nl-ndarray--axis (or axis 0) rank))
         (lanes (nl-ndarray--lanes a (list axis)))
         (len (nth 1 lanes))
         (data (nth 2 lanes))
         (n (nl-ndarray--product (car lanes)))
         (out (make-vector (* n length) 0)))
    (dotimes (i n)
      (let ((result (funcall function (nl-ndarray--lane data (* i len) len))))
        (dotimes (j length)
          (aset out (+ (* i length) j) (aref result j)))))
    ;; The lanes are last in OUT; move them back to AXIS.
    (let ((moved (nl-ndarray--make (append (car lanes) (list length)) type out))
          (order (number-sequence 0 (- rank 2))))
      (if (= axis (1- rank))
          moved
        (nl-ndarray-transpose
         moved (append (cl-subseq order 0 axis) (list (1- rank))
                       (nthcdr axis order)))))))

(defun nl-ndarray--axis-length (a axis)
  "Return the length of AXIS of A, or its size when AXIS is nil."
  (if axis
      (nth (nl-ndarray--axis axis (nl-ndarray-rank a)) (nl-ndarray-shape a))
    (nl-ndarray-size a)))

(defun nl-ndarray--accumulate (a axis function)
  "Return the running FUNCTION of A along AXIS."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (nl-ndarray--along a axis (nl-ndarray--axis-length a axis) (nl-ndarray-type a)
                       (lambda (v)
                         (let ((i 1))
                           (while (< i (length v))
                             (aset v i (funcall function (aref v (1- i)) (aref v i)))
                             (setq i (1+ i)))
                           v)))))

(cl-defun nl-ndarray-cumsum (a &key axis)
  "Return the running sum of A along AXIS (of the flattened array)."
  (nl-ndarray--accumulate a axis #'+))

(cl-defun nl-ndarray-cumprod (a &key axis)
  "Return the running product of A along AXIS (of the flattened array)."
  (nl-ndarray--accumulate a axis #'*))

(cl-defun nl-ndarray-diff (a &key (n 1) (axis -1))
  "Return the N-th difference of A along AXIS; xor for bools."
  (let* ((a (nl-ndarray-asarray a))
         (type (nl-ndarray-type a)))
    (dotimes (_ n a)
      (let ((len (max 0 (1- (nl-ndarray--axis-length a axis)))))
        (setq a (nl-ndarray--along
                 a axis len type
                 (lambda (v)
                   (let ((out (make-vector len 0)))
                     (dotimes (i len out)
                       (let ((p (aref v i))
                             (q (aref v (1+ i))))
                         (aset out i (if (eq type 'bool)
                                         (if (eq p q) :false t)
                                       (- q p)))))))))))))

;;;; Sorting and searching

(defun nl-ndarray--order (v)
  "Return the indices that sort vector V stably, nan last."
  (vconcat (sort (number-sequence 0 (1- (length v)))
                 (lambda (i j)
                   (let ((x (aref v i))
                         (y (aref v j)))
                     (cond ((nl-ndarray--less x y) t)
                           ((nl-ndarray--less y x) nil)
                           (t (< i j))))))))

(cl-defun nl-ndarray-sort (a &key (axis -1))
  "Return A sorted along AXIS (nil: flattened), nan last."
  (let* ((a (nl-ndarray-asarray a))
         (type (nl-ndarray-type a))
         (w (nl-ndarray--numeric a))
         (out (nl-ndarray--along w axis (nl-ndarray--axis-length w axis)
                                 (nl-ndarray-type w) #'nl-ndarray--sorted)))
    (if (eq type 'bool) (nl-ndarray-astype out 'bool) out)))

(cl-defun nl-ndarray-argsort (a &key (axis -1))
  "Return the indices that sort A along AXIS, equal elements in order."
  (let ((a (nl-ndarray--numeric (nl-ndarray-asarray a))))
    (nl-ndarray--along a axis (nl-ndarray--axis-length a axis) 'int
                       #'nl-ndarray--order)))

(cl-defun nl-ndarray-unique (a &key return-counts)
  "Return the sorted different elements of A, all nans as one.
With RETURN-COUNTS return the list (VALS COUNTS)."
  (let* ((a (nl-ndarray-asarray a))
         (sorted (nl-ndarray--sorted
                  (nl-ndarray-data (nl-ndarray--numeric a))))
         vals counts)
    (dotimes (i (length sorted))
      (let ((x (aref sorted i)))
        (if (and vals
                 (let ((y (car vals)))
                   (or (= x y)
                       (and (floatp x) (isnan x) (isnan y)))))
            (setcar counts (1+ (car counts)))
          (push x vals)
          (push 1 counts))))
    (let* ((v (vconcat (nreverse vals)))
           (type (nl-ndarray-type a))
           (out (nl-ndarray--make (list (length v)) type
                                  (nl-ndarray--cast-data v type))))
      (if return-counts
          (list out (nl-ndarray--make (list (length v)) 'int
                                      (vconcat (nreverse counts))))
        out))))

(defun nl-ndarray--bisect (v x right)
  "Return where X goes in the sorted vector V, after equals when RIGHT."
  (let ((low 0)
        (high (length v)))
    (while (< low high)
      (let ((mid (/ (+ low high) 2)))
        (if (if right
                (not (nl-ndarray--less x (aref v mid)))
              (nl-ndarray--less (aref v mid) x))
            (setq low (1+ mid))
          (setq high mid))))
    low))

(cl-defun nl-ndarray-searchsorted (sorted vals &key (side 'left))
  "Return where VALS go into the SORTED array of one axis to keep its order.
SIDE is `left' or `right' of equal elements."
  (let* ((s (nl-ndarray-data (nl-ndarray--numeric (nl-ndarray-asarray sorted))))
         (vals (nl-ndarray--numeric (nl-ndarray-asarray vals)))
         (out (nl-ndarray--unary-loop vals 'int x
                                      (nl-ndarray--bisect s x (eq side 'right)))))
    (if (nl-ndarray-shape vals) out (aref (nl-ndarray-data out) 0))))

(cl-defun nl-ndarray-bincount (a &key weights (minlength 0))
  "Return how often each non-negative int occurs in A.
With WEIGHTS add the weight of each occurrence instead."
  (let* ((data (nl-ndarray-data (nl-ndarray-asarray a)))
         (w (and weights (nl-ndarray-data (nl-ndarray-asarray weights 'float))))
         (n minlength))
    (dotimes (i (length data))
      (let ((x (aref data i)))
        (unless (and (integerp x) (>= x 0))
          (nl-ndarray--error "bincount needs non-negative ints"))
        (setq n (max n (1+ x)))))
    (when (and w (/= (length w) (length data)))
      (nl-ndarray--error "bincount: weights of another length"))
    (let ((out (make-vector n (if w 0.0 0))))
      (dotimes (i (length data))
        (let ((x (aref data i)))
          (aset out x (+ (aref out x) (if w (aref w i) 1)))))
      (nl-ndarray--make (list n) (if w 'float 'int) out))))

(cl-defun nl-ndarray-histogram (a &key (bins 10) range density)
  "Return (COUNTS EDGES) of the elements of A.
BINS is a number of equal bins over RANGE (LOW HIGH), or the edges.  The
last bin holds its upper edge.  With DENSITY the area is 1."
  (let* ((data (nl-ndarray-data (nl-ndarray--numeric (nl-ndarray-asarray a))))
         (edges
          (if (integerp bins)
              (let (low high)
                (when (< bins 1) (nl-ndarray--error "histogram: no bins"))
                (cond (range (setq low (nth 0 range) high (nth 1 range)))
                      ((= (length data) 0) (setq low 0 high 1))
                      (t (setq low (nl-ndarray--min data)
                               high (nl-ndarray--max data))))
                (when (or (nl-ndarray--less high low)
                          (isnan (float low)) (isnan (float high))
                          (= (abs (float low)) 1.0e+INF) (= (abs (float high)) 1.0e+INF))
                  (nl-ndarray--error "histogram: bad range %S %S" low high))
                (when (= low high)
                  (setq low (- low 0.5) high (+ high 0.5)))
                (nl-ndarray-data (nl-ndarray-linspace low high (1+ bins))))
            (nl-ndarray-data (nl-ndarray-asarray bins 'float))))
         (nbins (1- (length edges)))
         (counts (make-vector (max 0 nbins) 0)))
    (dotimes (i nbins)
      (when (> (aref edges i) (aref edges (1+ i)))
        (nl-ndarray--error "histogram: edges must not decrease")))
    (dotimes (i (length data))
      (let ((x (aref data i)))
        (unless (or (and (floatp x) (isnan x))
                    (< x (aref edges 0))
                    (> x (aref edges nbins)))
          (let ((k (min (1- nbins) (1- (nl-ndarray--bisect edges x t)))))
            (aset counts k (1+ (aref counts k)))))))
    (let ((out (nl-ndarray--make (list nbins) 'int counts))
          (edge-array (nl-ndarray--make (list (length edges)) 'float
                                        (vconcat edges))))
      (when density
        (let ((total (float (nl-ndarray--sum-int counts)))
              (d (make-vector nbins 0.0)))
          (dotimes (i nbins)
            (aset d i (/ (aref counts i) (- (aref edges (1+ i)) (aref edges i)) total)))
          (setq out (nl-ndarray--make (list nbins) 'float d))))
      (list out edge-array))))

;;;; Interpolation, integration, convolution, polynomials

(cl-defun nl-ndarray-interp (x xp fp &key left right)
  "Return the piecewise linear function through XP, FP at X.
XP must increase.  LEFT and RIGHT replace the end vals outside XP."
  (let* ((x (nl-ndarray-asarray x 'float))
         (xp (nl-ndarray-data (nl-ndarray-asarray xp 'float)))
         (fp (nl-ndarray-data (nl-ndarray-asarray fp 'float)))
         (n (length xp))
         (low (float (or left (and (> n 0) (aref fp 0)) 0)))
         (high (float (or right (and (> n 0) (aref fp (1- n))) 0))))
    (unless (and (> n 0) (= n (length fp)))
      (nl-ndarray--error "interp: XP and FP must have the same, nonzero length"))
    (let ((out (nl-ndarray--unary-loop
                x 'float v
                (cond ((isnan v) v)
                      ((< v (aref xp 0)) low)
                      ((> v (aref xp (1- n))) high)
                      (t (let ((i (1- (nl-ndarray--bisect xp v t))))
                           (cond ((>= i (1- n)) (aref fp (1- n)))
                                 ((= v (aref xp i)) (aref fp i))
                                 (t (+ (aref fp i)
                                       (* (/ (- (aref fp (1+ i)) (aref fp i))
                                             (- (aref xp (1+ i)) (aref xp i)))
                                          (- v (aref xp i))))))))))))
      (if (nl-ndarray-shape x) out (aref (nl-ndarray-data out) 0)))))

(cl-defun nl-ndarray-trapezoid (y &key x (dx 1.0) (axis -1))
  "Return the integral of Y along AXIS by the trapezoidal rule.
The sample points are X (one axis) or DX apart."
  (let* ((y (nl-ndarray-asarray y 'float))
         (axis (nl-ndarray--axis axis (nl-ndarray-rank y)))
         (len (nth axis (nl-ndarray-shape y)))
         (x (and x (nl-ndarray-data (nl-ndarray-asarray x 'float)))))
    (when (and x (/= (length x) len))
      (nl-ndarray--error "trapezoid: X has %d points for %d vals" (length x) len))
    (nl-ndarray--reduce
     y axis nil 'float
     (lambda (v)
       (let ((parts (make-vector (max 0 (1- len)) 0.0)))
         (dotimes (i (length parts))
           (aset parts i (* (if x (- (aref x (1+ i)) (aref x i)) dx)
                            0.5
                            (+ (aref v i) (aref v (1+ i))))))
         (nl-ndarray--sum-float parts))))))

(cl-defun nl-ndarray-convolve (a b &key (mode 'full))
  "Return the discrete convolution of the one-axis arrays A and B.
MODE is `full', `same' (the length of the longer) or `valid'."
  (let* ((o (nl-ndarray--operands a b))
         (x (nl-ndarray-data (nth 0 o)))
         (y (nl-ndarray-data (nth 1 o)))
         (type (nth 2 o)))
    (when (< (length x) (length y))
      (cl-rotatef x y))
    (let* ((n (length x))
           (m (length y))
           (full (make-vector (max 0 (+ n m -1)) (if (eq type 'float) 0.0 0))))
      (when (= m 0) (nl-ndarray--error "convolve: an empty array"))
      (dotimes (i n)
        (dotimes (j m)
          (aset full (+ i j) (+ (aref full (+ i j)) (* (aref x i) (aref y j))))))
      (let ((start 0)
            (len (length full)))
        (cond ((eq mode 'full))
              ((eq mode 'same) (setq start (/ (1- m) 2) len n))
              ((eq mode 'valid) (setq start (1- m) len (1+ (- n m))))
              (t (nl-ndarray--error "convolve: unknown mode %S" mode)))
        (nl-ndarray--make (list len) type (nl-ndarray--lane full start len))))))

(defun nl-ndarray-polyval (coefficients x)
  "Return the polynomial with COEFFICIENTS, highest power first, at X."
  (let* ((o (nl-ndarray--operands coefficients x))
         (c (nl-ndarray-data (nth 0 o)))
         (type (nth 2 o))
         (out (nl-ndarray--unary-loop
               (nth 1 o) type v
               (let ((r (if (eq type 'float) 0.0 0)))
                 (dotimes (i (length c) r)
                   (setq r (+ (* r v) (aref c i))))))))
    (if (nl-ndarray-shape (nth 1 o)) out (aref (nl-ndarray-data out) 0))))

(cl-defun nl-ndarray-cov (a &key y (ddof 1) (rowvar t))
  "Return the covariance matrix of the variables in the rows of A.
Y adds more variables; with ROWVAR nil the variables are the columns.
One variable gives a number."
  (let* ((matrix (lambda (z)
                   (let ((z (nl-ndarray-asarray z 'float)))
                     (cond ((< (nl-ndarray-rank z) 2) (nl-ndarray-reshape z 1 -1))
                           ((> (nl-ndarray-rank z) 2)
                            (nl-ndarray--error "cov: rank above 2"))
                           ((and (not rowvar) (/= (car (nl-ndarray-shape z)) 1))
                            (nl-ndarray-transpose z))
                           (t z)))))
         (m (funcall matrix a)))
    (when y
      (setq m (nl-ndarray-concatenate (list m (funcall matrix y)))))
    (let* ((rows (nth 0 (nl-ndarray-shape m)))
           (cols (nth 1 (nl-ndarray-shape m)))
           (data (nl-ndarray-data m))
           (centred (make-vector rows nil))
           (out (make-vector (* rows rows) 0.0)))
      (dotimes (i rows)
        (let* ((row (nl-ndarray--lane data (* i cols) cols))
               (mean (nl-ndarray--mean row)))
          (dotimes (j cols)
            (aset row j (- (aref row j) mean)))
          (aset centred i row)))
      (dotimes (i rows)
        (dotimes (j rows)
          (let ((p (make-vector cols 0.0)))
            (dotimes (k cols)
              (aset p k (* (aref (aref centred i) k) (aref (aref centred j) k))))
            (aset out (+ (* i rows) j)
                  (/ (nl-ndarray--sum-float p) (float (max 0 (- cols ddof))))))))
      (if (= rows 1)
          (aref out 0)
        (nl-ndarray--make (list rows rows) 'float out)))))

(cl-defun nl-ndarray-corrcoef (a &key y (rowvar t))
  "Return the correlation coefficients of the variables in the rows of A."
  (let ((c (nl-ndarray-cov a :y y :rowvar rowvar)))
    (if (numberp c)
        (/ c c)
      (let* ((n (car (nl-ndarray-shape c)))
             (data (nl-ndarray-data c))
             (dev (make-vector n 0.0))
             (out (make-vector (* n n) 0.0)))
        (dotimes (i n)
          (aset dev i (sqrt (aref data (+ (* i n) i)))))
        (dotimes (i n)
          (dotimes (j n)
            (let ((r (/ (aref data (+ (* i n) j)) (aref dev i) (aref dev j))))
              (aset out (+ (* i n) j)
                    (cond ((isnan r) r) ((> r 1.0) 1.0) ((< r -1.0) -1.0) (t r))))))
        (nl-ndarray--make (list n n) 'float out)))))

(provide 'nl-ndarray-math)
;;; nl-ndarray-math.el ends here
