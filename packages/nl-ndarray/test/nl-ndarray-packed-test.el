;;; nl-ndarray-packed-test.el --- tests of packed arrays -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-ndarray-packed)

(defconst nl-ndarray-packed-test--lengths '(0 1 3 4 5 7 8 1000))

(defvar nl-ndarray-packed-test--seed 1)

(defun nl-ndarray-packed-test--rand (n)
  (setq nl-ndarray-packed-test--seed
        (% (+ (* nl-ndarray-packed-test--seed 1103515245) 12345) 2147483648))
  (% (/ nl-ndarray-packed-test--seed 65536) n))

(defun nl-ndarray-packed-test--number ()
  "Return a random double, often a special one."
  (let ((r (nl-ndarray-packed-test--rand 16)))
    (cond ((= r 0) (read (format "%d.0e+NaN" (nl-ndarray-packed-test--rand 900))))
          ((= r 1) (- (read (format "%d.0e+NaN"
                                    (nl-ndarray-packed-test--rand 900)))))
          ((= r 2) 1.0e+INF)
          ((= r 3) -1.0e+INF)
          ((= r 4) -0.0)
          ((= r 5) 0.0)
          ((= r 6) (ldexp (float (1+ (nl-ndarray-packed-test--rand 1000))) -1074))
          (t (/ (- (nl-ndarray-packed-test--rand 20000) 10000) 7.0)))))

(defun nl-ndarray-packed-test--vector (n &optional plain)
  "Return N random doubles; without special values when PLAIN."
  (let ((v (make-vector n 0.0)))
    (dotimes (i n)
      (aset v i (if plain
                    (/ (- (nl-ndarray-packed-test--rand 2000) 1000) 13.0)
                  (nl-ndarray-packed-test--number))))
    v))

(defun nl-ndarray-packed-test--bits (x)
  "Return a value that is `equal' only for the same double."
  (if (vectorp x)
      (mapcar #'nl-ndarray-packed-test--bits (append x nil))
    (nl-ndarray-packed--encode-double x)))

(defun nl-ndarray-packed-test--result (x)
  "Reduce X, an array or a number, to its bits."
  (if (nl-ndarray-packed-p x)
      (progn
        (unless (nl-ndarray-packed-vec x)
          (let ((i (nl-ndarray-packed-len x)))
            (while (< i (nl-ndarray-packed-cap x))
              (should (equal (nl-ndarray-packed-test--bits
                              (nl-ndarray-packed--peek (nl-ndarray-packed-addr x) i))
                             '(0 0 0 0 0 0 0 0)))
              (setq i (1+ i)))))
        (nl-ndarray-packed-test--bits (nl-ndarray-packed-to-vector x)))
    (nl-ndarray-packed-test--bits x)))

(defmacro nl-ndarray-packed-test--each-kind (&rest body)
  "Run BODY with Lisp arrays and, where possible, with native ones."
  `(dolist (force (if (nl-ndarray-packed-available-p) '(t nil) '(t)))
     (let ((nl-ndarray-packed-force-lisp force))
       ,@body)))

(defmacro nl-ndarray-packed-test--fails (&rest body)
  `(should-error (progn ,@body) :type 'nl-ndarray-error))

(defun nl-ndarray-packed-test--arr (v) (nl-ndarray-packed-from-vector v))

(defun nl-ndarray-packed-test--map (f a &optional b)
  (let ((v (make-vector (length a) 0.0)))
    (dotimes (i (length a))
      (aset v i (if b (funcall f (aref a i) (aref b i)) (funcall f (aref a i)))))
    v))

(ert-deftest nl-ndarray-packed-test-arithmetic ()
  (nl-ndarray-packed-test--each-kind
   (dolist (n nl-ndarray-packed-test--lengths)
     (let* ((u (nl-ndarray-packed-test--vector n))
            (v (nl-ndarray-packed-test--vector n))
            (k (nl-ndarray-packed-test--number))
            (a (nl-ndarray-packed-test--arr u))
            (b (nl-ndarray-packed-test--arr v)))
       (dolist (op (list (cons #'nl-ndarray-packed-add #'+)
                         (cons #'nl-ndarray-packed-sub #'-)
                         (cons #'nl-ndarray-packed-mul #'*)
                         (cons #'nl-ndarray-packed-div #'/)))
         (let ((f (car op))
               (g (cdr op)))
           (should (equal (nl-ndarray-packed-test--result (funcall f a b))
                          (nl-ndarray-packed-test--bits
                           (nl-ndarray-packed-test--map g u v))))
           (should (equal (nl-ndarray-packed-test--result (funcall f a k))
                          (nl-ndarray-packed-test--bits
                           (nl-ndarray-packed-test--map
                            (lambda (x) (funcall g x k)) u))))
           (should (equal (nl-ndarray-packed-test--result (funcall f k a))
                          (nl-ndarray-packed-test--bits
                           (nl-ndarray-packed-test--map
                            (lambda (x) (funcall g k x)) u))))
           ;; DEST is an input, on either side.
           (dolist (which '(0 1))
             (let* ((c (nl-ndarray-packed-copy a))
                    (d (nl-ndarray-packed-copy b))
                    (r (funcall f c d (if (= which 0) c d))))
               (should (eq r (if (= which 0) c d)))
               (should (equal (nl-ndarray-packed-test--result r)
                              (nl-ndarray-packed-test--bits
                               (nl-ndarray-packed-test--map g u v))))))))
       (dolist (op (list (cons #'nl-ndarray-packed-sqrt #'sqrt)
                         (cons #'nl-ndarray-packed-abs #'abs)
                         (cons #'nl-ndarray-packed-negative #'-)))
         (let ((want (nl-ndarray-packed-test--bits
                      (nl-ndarray-packed-test--map (cdr op) u)))
               (c (nl-ndarray-packed-copy a)))
           (should (equal (nl-ndarray-packed-test--result (funcall (car op) a))
                          want))
           (should (eq (funcall (car op) c c) c))
           (should (equal (nl-ndarray-packed-test--result c) want))))))))

(ert-deftest nl-ndarray-packed-test-making ()
  (nl-ndarray-packed-test--each-kind
   (dolist (n nl-ndarray-packed-test--lengths)
     (let* ((u (nl-ndarray-packed-test--vector n))
            (a (nl-ndarray-packed-test--arr u))
            (want (nl-ndarray-packed-test--bits u)))
       (should (= (nl-ndarray-packed-length a) n))
       (should (equal (nl-ndarray-packed-test--result a) want))
       (should (equal (nl-ndarray-packed-test--result (nl-ndarray-packed-copy a))
                      want))
       (let ((s (nl-ndarray-packed-to-bytes a)))
         (should (= (length s) (* 8 n)))
         (should-not (multibyte-string-p s))
         (should (equal (append s nil) (apply #'append want)))
         (should (equal (nl-ndarray-packed-test--result
                         (nl-ndarray-packed-from-bytes s))
                        want)))
       (dotimes (i (min n 9))
         (should (equal (nl-ndarray-packed-test--bits (nl-ndarray-packed-ref a i))
                        (nl-ndarray-packed-test--bits (aref u i)))))
       (should (equal (nl-ndarray-packed-test--result (nl-ndarray-packed-make n))
                      (nl-ndarray-packed-test--bits (make-vector n 0.0))))
       (should (equal (nl-ndarray-packed-test--result
                       (nl-ndarray-packed-make n 3))
                      (nl-ndarray-packed-test--bits (make-vector n 3.0))))
       (should (eq (nl-ndarray-packed-fill a -0.0) a))
       (should (equal (nl-ndarray-packed-test--result a)
                      (nl-ndarray-packed-test--bits (make-vector n -0.0))))
       (let ((r (make-vector n 0.0)))
         (dotimes (i n) (aset r i (+ 0.25 (* (float i) -1.1))))
         (should (equal (nl-ndarray-packed-test--result
                         (nl-ndarray-packed-range 0.25 -1.1 n))
                        (nl-ndarray-packed-test--bits r))))))))

(defun nl-ndarray-packed-test--lanes (v)
  (let ((l (vector 0.0 0.0 0.0 0.0)))
    (dotimes (i (length v))
      (aset l (% i 4) (+ (aref l (% i 4)) (aref v i))))
    (+ (+ (aref l 0) (aref l 2)) (+ (aref l 1) (aref l 3)))))

(defun nl-ndarray-packed-test--extreme (v maxp)
  (let (nan (best (aref v 0)))
    (mapc (lambda (x)
            (cond ((isnan x) (setq nan t))
                  ((if maxp (> x best) (< x best)) (setq best x))
                  ((and (= x 0) (= best 0)
                        (eq (< (copysign 1.0 x) 0) (not maxp)))
                   (setq best x))))
          v)
    (if nan 0.0e+NaN best)))

(ert-deftest nl-ndarray-packed-test-reductions ()
  (nl-ndarray-packed-test--each-kind
   (dolist (n nl-ndarray-packed-test--lengths)
     (dolist (plain '(t nil))
       (let* ((u (nl-ndarray-packed-test--vector n plain))
              (v (nl-ndarray-packed-test--vector n plain))
              (a (nl-ndarray-packed-test--arr u))
              (b (nl-ndarray-packed-test--arr v)))
         (should (equal (nl-ndarray-packed-test--bits (nl-ndarray-packed-sum a))
                        (nl-ndarray-packed-test--bits
                         (nl-ndarray-packed-test--lanes u))))
         (should (equal (nl-ndarray-packed-test--bits (nl-ndarray-packed-dot a b))
                        (nl-ndarray-packed-test--bits
                         (nl-ndarray-packed-test--lanes
                          (nl-ndarray-packed-test--map #'* u v)))))
         (if (= n 0)
             (progn (nl-ndarray-packed-test--fails (nl-ndarray-packed-min a))
                    (nl-ndarray-packed-test--fails (nl-ndarray-packed-max a)))
           (should (equal (nl-ndarray-packed-test--bits (nl-ndarray-packed-min a))
                          (nl-ndarray-packed-test--bits
                           (nl-ndarray-packed-test--extreme u nil))))
           (should (equal (nl-ndarray-packed-test--bits (nl-ndarray-packed-max a))
                          (nl-ndarray-packed-test--bits
                           (nl-ndarray-packed-test--extreme u t))))))))
   ;; Signed zeros and a single NaN in every position.
   (dotimes (n 9)
     (dotimes (at (1+ n))
       (let ((lo (make-vector (1+ n) 0.0))
             (hi (make-vector (1+ n) -0.0))
             (bad (make-vector (1+ n) 1.0)))
         (aset lo at -0.0)
         (aset hi at 0.0)
         (aset bad at (- 0.0e+NaN))
         (should (equal (nl-ndarray-packed-test--bits
                         (nl-ndarray-packed-min (nl-ndarray-packed-test--arr lo)))
                        (nl-ndarray-packed-test--bits -0.0)))
         (should (equal (nl-ndarray-packed-test--bits
                         (nl-ndarray-packed-max (nl-ndarray-packed-test--arr hi)))
                        (nl-ndarray-packed-test--bits 0.0)))
         (should (isnan (nl-ndarray-packed-min (nl-ndarray-packed-test--arr bad))))
         (should (isnan (nl-ndarray-packed-max
                         (nl-ndarray-packed-test--arr bad)))))))))

(ert-deftest nl-ndarray-packed-test-matmul ()
  (nl-ndarray-packed-test--each-kind
   (dolist (dims '((0 0 0) (0 2 3) (2 0 3) (2 3 0) (1 1 1) (2 3 5) (3 4 4)
                   (5 2 7) (4 5 8) (3 3 9)))
     (dolist (plain '(t nil))
       (let* ((m (nth 0 dims))
              (k (nth 1 dims))
              (n (nth 2 dims))
              (u (nl-ndarray-packed-test--vector (* m k) plain))
              (v (nl-ndarray-packed-test--vector (* k n) plain))
              (want (make-vector (* m n) 0.0)))
         (dotimes (i m)
           (dotimes (j n)
             (let ((s 0.0))
               (dotimes (p k)
                 (setq s (+ s (* (aref u (+ (* i k) p)) (aref v (+ (* p n) j))))))
               (aset want (+ (* i n) j) s))))
         (should (equal (nl-ndarray-packed-test--result
                         (nl-ndarray-packed-matmul
                          (nl-ndarray-packed-test--arr u)
                          (nl-ndarray-packed-test--arr v) m k n))
                        (nl-ndarray-packed-test--bits want))))))
   (nl-ndarray-packed-test--fails
     (nl-ndarray-packed-matmul (nl-ndarray-packed-make 6)
                               (nl-ndarray-packed-make 6) 2 3 3))))

(ert-deftest nl-ndarray-packed-test-errors ()
  (nl-ndarray-packed-test--each-kind
   (let ((a (nl-ndarray-packed-make 3 1.0))
         (b (nl-ndarray-packed-make 4 1.0)))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-ref a 3))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-ref a -4))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-set a 3 0.0))
     (should (= (nl-ndarray-packed-set a -1 5) 5.0))
     (should (= (nl-ndarray-packed-ref a 2) 5.0))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-make -1))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-from-bytes "abc"))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-add 1 2))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-add a "x"))
     (dolist (f (list (lambda () (nl-ndarray-packed-add a b))
                      (lambda () (nl-ndarray-packed-add a a b))
                      (lambda () (nl-ndarray-packed-dot a b))))
       (let ((err (should-error (funcall f) :type 'nl-ndarray-error)))
         (should (string-match-p "3 and 4\\|4 and 3" (cadr err)))))
     (should-not (nl-ndarray-packed-free a))
     (dolist (f (list (lambda () (nl-ndarray-packed-free a))
                      (lambda () (nl-ndarray-packed-ref a 0))
                      (lambda () (nl-ndarray-packed-length a))
                      (lambda () (nl-ndarray-packed-sum a))
                      (lambda () (nl-ndarray-packed-to-vector a))
                      (lambda () (nl-ndarray-packed-to-bytes a))
                      (lambda () (nl-ndarray-packed-add a 1))
                      (lambda () (nl-ndarray-packed-add b 1 a))
                      (lambda () (nl-ndarray-packed-fill a 0))
                      (lambda () (nl-ndarray-packed-matmul a a 1 3 1))))
       (should-error (funcall f) :type 'nl-ndarray-error)))))

(defun nl-ndarray-packed-test--expr (depth)
  "Return a random expression of x, y and k."
  (if (or (= depth 0) (= 0 (nl-ndarray-packed-test--rand 4)))
      (let ((r (nl-ndarray-packed-test--rand 6)))
        (cond ((< r 2) 'x) ((< r 3) 'y) ((< r 5) 'k)
              (t (/ (- (nl-ndarray-packed-test--rand 40) 20) 8.0))))
    (let ((op (nth (nl-ndarray-packed-test--rand 8) '(+ - * / sqrt abs min max))))
      (cons op (if (memq op '(sqrt abs))
                   (list (nl-ndarray-packed-test--expr (1- depth)))
                 (let (args)
                   (dotimes (_ (nth (nl-ndarray-packed-test--rand 6)
                                    '(1 2 2 2 2 3)))
                     (push (nl-ndarray-packed-test--expr (1- depth)) args))
                   args))))))

(ert-deftest nl-ndarray-packed-test-fusion ()
  (setq nl-ndarray-packed-test--seed 7)
  (dotimes (round 240)
    (let* ((expr (nl-ndarray-packed-test--expr 4))
           (n (nth (% round 8) '(0 1 3 4 5 7 8 11)))
           (u (nl-ndarray-packed-test--vector n))
           (v (nl-ndarray-packed-test--vector n))
           (w (nl-ndarray-packed-test--vector n))
           (scalar (= 0 (% (/ round 8) 2)))
           (k (nl-ndarray-packed-test--number))
           (plain (eval (list 'lambda '(x y k) expr) t))
           (want (make-vector n 0.0)))
      (dotimes (i n)
        (aset want i (funcall plain (aref u i) (aref v i)
                              (if scalar k (aref w i)))))
      (nl-ndarray-packed-test--each-kind
       (let ((f (nl-ndarray-packed-compile '(x y k) expr))
             (got nil))
         (setq got (funcall f (nl-ndarray-packed-test--arr u)
                            (nl-ndarray-packed-test--arr v)
                            (if scalar k (nl-ndarray-packed-test--arr w))))
         (unless (equal (nl-ndarray-packed-test--result got)
                        (nl-ndarray-packed-test--bits want))
           (ert-fail (list expr :lisp force :scalar scalar n))))))))

(ert-deftest nl-ndarray-packed-test-fusion-many-arguments ()
  ;; Every choice of NaNs and signed zeros in four places.
  (let* ((values (list 1.0 -0.0 0.0 (read "1.0e+NaN") (read "2.0e+NaN")))
         (n (expt 5 4))
         (columns (mapcar (lambda (step)
                            (let ((v (make-vector n 0.0)))
                              (dotimes (i n)
                                (aset v i (nth (% (/ i step) 5) values)))
                              v))
                          '(1 5 25 125))))
    (dolist (expr '((min a b c) (max a b c) (min a b c d) (max a b c d)
                    (+ a b c d) (- a b c) (* a b c) (/ a b c)
                    (+ a) (- a) (/ a) (min a)))
      (let ((want (apply #'cl-mapcar (eval (list 'lambda '(a b c d) expr) t)
                         (mapcar (lambda (c) (append c nil)) columns))))
        (nl-ndarray-packed-test--each-kind
         (should (equal (nl-ndarray-packed-test--result
                         (apply (nl-ndarray-packed-compile '(a b c d) expr)
                                (mapcar #'nl-ndarray-packed-test--arr columns)))
                        (mapcar #'nl-ndarray-packed-test--bits want))))))))

(ert-deftest nl-ndarray-packed-test-fusion-limits ()
  (nl-ndarray-packed-test--each-kind
   (let ((deep 'x))
     (dotimes (_ 15) (setq deep (list '+ 'x deep)))
     (should (equal (nl-ndarray-packed-to-vector
                     (funcall (nl-ndarray-packed-compile '(x) deep)
                              (nl-ndarray-packed-make 5 1.0)))
                    (make-vector 5 16.0)))
     (nl-ndarray-packed-test--fails
       (nl-ndarray-packed-compile '(x) (list '+ 'x deep))))
   (let ((f (nl-ndarray-packed-compile '(x k) '(* x k)))
         (a (nl-ndarray-packed-range 0 1 5)))
     (should (eq (funcall f a 3 a) a))
     (should (equal (nl-ndarray-packed-to-vector a) [0.0 3.0 6.0 9.0 12.0]))
     (nl-ndarray-packed-test--fails (funcall f a 3 7)))
   (nl-ndarray-packed-test--fails (nl-ndarray-packed-compile '(x) '(exp x)))
   (nl-ndarray-packed-test--fails (nl-ndarray-packed-compile '(x) '(+ x z)))
   (nl-ndarray-packed-test--fails (nl-ndarray-packed-compile '(x) '(sqrt x x)))
   (nl-ndarray-packed-test--fails
     (funcall (nl-ndarray-packed-compile '(x) '(+ x 1)) 2))))

(ert-deftest nl-ndarray-packed-test-native-equals-lisp ()
  (skip-unless (nl-ndarray-packed-available-p))
  (setq nl-ndarray-packed-test--seed 99)
  (dolist (n '(0 1 5 8 1000 1001))
    (let* ((u (nl-ndarray-packed-test--vector n))
           (v (nl-ndarray-packed-test--vector n))
           (run (lambda (force)
                  (let* ((nl-ndarray-packed-force-lisp force)
                         (a (nl-ndarray-packed-test--arr u))
                         (b (nl-ndarray-packed-test--arr v)))
                    (should (eq (not (nl-ndarray-packed-vec a)) (not force)))
                    (append
                     (mapcar
                      #'nl-ndarray-packed-to-bytes
                      (list (nl-ndarray-packed-add a b)
                            (nl-ndarray-packed-sub a b)
                            (nl-ndarray-packed-mul a b)
                            (nl-ndarray-packed-div a b)
                            (nl-ndarray-packed-sqrt a)
                            (nl-ndarray-packed-abs a)
                            (nl-ndarray-packed-negative a)))
                     (mapcar #'nl-ndarray-packed-test--bits
                             (cons (nl-ndarray-packed-sum a)
                                   (cons (nl-ndarray-packed-dot a b)
                                         (and (> n 0)
                                              (list (nl-ndarray-packed-min a)
                                                    (nl-ndarray-packed-max a)))))))))))
      (should (equal (funcall run nil) (funcall run t))))))

(ert-deftest nl-ndarray-packed-test-mixed-kinds ()
  (skip-unless (nl-ndarray-packed-available-p))
  (let* ((a (nl-ndarray-packed-range 1 1 6))
         (b (let ((nl-ndarray-packed-force-lisp t))
              (nl-ndarray-packed-range 1 1 6))))
    (should (equal (nl-ndarray-packed-to-vector (nl-ndarray-packed-add a b))
                   [2.0 4.0 6.0 8.0 10.0 12.0]))
    (should (= (nl-ndarray-packed-dot a b) 91.0))
    (should (equal (nl-ndarray-packed-to-vector (nl-ndarray-packed-matmul a b 2 3 2))
                   [22.0 28.0 49.0 64.0]))))

;;;; Lisp vectors

(defconst nl-ndarray-packed-test--block-lengths
  '(0 1 2 3 4 5 6 7 8 9 4095 4096 4097 10000))

(defun nl-ndarray-packed-test--double (sign e high low)
  "Return the bytes of the double with SIGN, exponent E and mantissa HIGH:LOW."
  (apply #'unibyte-string
         (append (nl-ndarray-packed--le low 4)
                 (nl-ndarray-packed--le
                  (logior (ash sign 31) (ash e 20) high) 4))))

(defun nl-ndarray-packed-test--word ()
  (+ (ash (nl-ndarray-packed-test--rand 65536) 16)
     (nl-ndarray-packed-test--rand 65536)))

(defun nl-ndarray-packed-test--specials (signaling)
  "Bytes of the values at the edges; signaling NaNs only when SIGNALING."
  (let (out)
    (dolist (sign '(0 1))
      (dolist (x (append '((0 0 0) (0 0 1) (0 #xfffff #xffffffff) (1 0 0)
                           (#x7fe #xfffff #xffffffff) (#x7ff 0 0)
                           (#x7ff #x80000 0) (#x7ff #x80000 5)
                           (#x7ff #xfffff #xffffffff) (1023 0 0) (1075 0 1)
                           (852 0 0) (852 #xfffff #xffffffff) (853 0 0)
                           (853 #xfffff #xffffffff) (1107 0 0)
                           (1107 #xfffff #xffffffff) (1108 0 0))
                         (and signaling '((#x7ff 0 1) (#x7ff #x7ffff 9)))))
        (push (apply #'nl-ndarray-packed-test--double sign x) out)))
    (nreverse out)))

(defun nl-ndarray-packed-test--image (n signaling)
  "Return the bytes of N doubles: the edges, then random bit patterns.
Every exponent occurs in a long image."
  (let ((special (nl-ndarray-packed-test--specials signaling))
        out)
    (dotimes (i n)
      (push (if special
                (pop special)
              (let ((e (if (= 0 (% i 3))
                           (+ 850 (nl-ndarray-packed-test--rand 262))
                         (% i 2048)))
                    (high (% (nl-ndarray-packed-test--word) #x100000))
                    (low (nl-ndarray-packed-test--word)))
                (when (and (not signaling) (= e #x7ff))
                  (setq high (logior high #x80000)))
                (nl-ndarray-packed-test--double
                 (nl-ndarray-packed-test--rand 2) e high low)))
            out))
    (apply #'concat (nreverse out))))

(defun nl-ndarray-packed-test--same (x y)
  "Non-nil when X and Y are the same double, signs and NaN payloads included."
  (and (floatp x) (floatp y)
       (if (isnan x)
           (and (isnan y) (equal (format "%S" x) (format "%S" y)))
         (and (= x y) (= (copysign 1.0 x) (copysign 1.0 y))))))

(defun nl-ndarray-packed-test--differences (a v start)
  "Count the elements of A that V does not hold from START."
  (let ((bad 0))
    (dotimes (i (nl-ndarray-packed-length a))
      (unless (nl-ndarray-packed-test--same (nl-ndarray-packed-ref a i)
                                            (aref v (+ start i)))
        (setq bad (1+ bad))))
    bad))

(ert-deftest nl-ndarray-packed-test-vectors-bits ()
  (skip-unless (nl-ndarray-packed-available-p))
  (setq nl-ndarray-packed-test--seed 7)
  (dolist (n nl-ndarray-packed-test--block-lengths)
    (let* ((image (nl-ndarray-packed-test--image n t))
           (a (nl-ndarray-packed-from-bytes image))
           (v (nl-ndarray-packed-to-vector a))
           (b (nl-ndarray-packed-from-vector v))
           (wide (make-vector (+ n 5) 'untouched)))
      (should (= (length v) n))
      (should (= 0 (nl-ndarray-packed-test--differences a v 0)))
      (should (equal (nl-ndarray-packed-to-bytes b) image))
      (nl-ndarray-packed-test--result b)
      (should (eq (nl-ndarray-packed-copy-to-vector a wide 3) wide))
      (should (= 0 (nl-ndarray-packed-test--differences a wide 3)))
      (dolist (i (list 0 1 2 (+ n 3) (+ n 4)))
        (should (eq (aref wide i) 'untouched)))
      (nl-ndarray-packed-fill b 0)
      (should (eq (nl-ndarray-packed-copy-from-vector b wide 3) b))
      (should (equal (nl-ndarray-packed-to-bytes b) image))
      (mapc #'nl-ndarray-packed-free (list a b)))))

(ert-deftest nl-ndarray-packed-test-vectors-fallback ()
  (setq nl-ndarray-packed-test--seed 11)
  (dolist (n '(0 1 2 3 4 5 6 7 8 9 4097))
    (let* ((image (nl-ndarray-packed-test--image n nil))
           (run (lambda (force)
                  (let* ((nl-ndarray-packed-force-lisp force)
                         (a (nl-ndarray-packed-from-bytes image))
                         (v (nl-ndarray-packed-to-vector a))
                         (b (nl-ndarray-packed-from-vector v))
                         (wide (make-vector (+ n 2) 0)))
                    (should (= 0 (nl-ndarray-packed-test--differences a v 0)))
                    (should (= 0 (nl-ndarray-packed-test--differences b v 0)))
                    (nl-ndarray-packed-copy-to-vector a wide 1)
                    (should (= 0 (nl-ndarray-packed-test--differences a wide 1)))
                    (should (eql (aref wide 0) 0))
                    (should (eql (aref wide (1+ n)) 0))
                    (nl-ndarray-packed-copy-from-vector b wide 1)
                    (should (= 0 (nl-ndarray-packed-test--differences b v 0)))
                    v)))
           (lisp (funcall run t)))
      (when (nl-ndarray-packed-available-p)
        (let ((native (funcall run nil)))
          (dotimes (i n)
            (should (nl-ndarray-packed-test--same (aref native i)
                                                  (aref lisp i)))))))))

(ert-deftest nl-ndarray-packed-test-vectors-integers ()
  (nl-ndarray-packed-test--each-kind
   (let* ((v [1 -5 0 9007199254740993 -9007199254740993 4611686018427387 7
              2.5 -3])
          (a (nl-ndarray-packed-from-vector v)))
     (dotimes (i (length v))
       (should (nl-ndarray-packed-test--same (nl-ndarray-packed-ref a i)
                                             (float (aref v i))))))))

(ert-deftest nl-ndarray-packed-test-vectors-control ()
  ;; The comparison of the other tests must notice a wrong fast path.
  (skip-unless (nl-ndarray-packed-available-p))
  (let* ((a (nl-ndarray-packed-range 1 1 100))
         (wrong (copy-sequence (nl-ndarray-packed--powers))))
    (dotimes (i (length wrong))
      (aset wrong i (* 2 (aref wrong i))))
    (let ((nl-ndarray-packed--powers wrong))
      (should (= 100 (nl-ndarray-packed-test--differences
                      a (nl-ndarray-packed-to-vector a) 0))))
    (should-not (nl-ndarray-packed-test--same 0.0 -0.0))
    (should-not (nl-ndarray-packed-test--same 0.0e+NaN 5.0e+NaN))
    (should-not (nl-ndarray-packed-test--same 0.0e+NaN -0.0e+NaN))))

(ert-deftest nl-ndarray-packed-test-vectors-bounds ()
  (nl-ndarray-packed-test--each-kind
   (let ((a (nl-ndarray-packed-make 3 1.0)))
     (dolist (f (list #'nl-ndarray-packed-copy-to-vector
                      #'nl-ndarray-packed-copy-from-vector))
       (dolist (args (list (list (make-vector 2 0.0))
                           (list (make-vector 3 0.0) 1)
                           (list (make-vector 5 0.0) 3)
                           (list (make-vector 5 0.0) -1)
                           (list (make-vector 5 0.0) 1.0)
                           (list (list 1 2 3))))
         (nl-ndarray-packed-test--fails (apply f a args)))
       (funcall f a (make-vector 5 0.0) 2))
     (nl-ndarray-packed-test--fails (nl-ndarray-packed-from-vector '(1)))
     (let ((empty (nl-ndarray-packed-make 0))
           (v (vector 'x)))
       (should (eq (nl-ndarray-packed-copy-to-vector empty v 1) v))
       (nl-ndarray-packed-test--fails
        (nl-ndarray-packed-copy-to-vector empty v 2))))))

(defun nl-ndarray-packed-test--mapped ()
  "Return the size of the address space in kB."
  (with-temp-buffer
    (insert-file-contents "/proc/self/status")
    (goto-char (point-min))
    (re-search-forward "^VmSize:[ \t]*\\([0-9]+\\)")
    (string-to-number (match-string 1))))

(ert-deftest nl-ndarray-packed-test-vectors-not-numbers ()
  (nl-ndarray-packed-test--each-kind
   (dolist (at '(0 2 3 4 8))
     (let ((v (make-vector 9 1.0)))
       (aset v at "x")
       (nl-ndarray-packed-test--fails (nl-ndarray-packed-from-vector v))
       (nl-ndarray-packed-test--fails
        (nl-ndarray-packed-copy-from-vector (nl-ndarray-packed-make 9) v)))))
  (when (nl-ndarray-packed-available-p)
    ;; Each array of 100000 elements maps about 800 kB.
    (let ((v (make-vector 100000 1.0))
          (before nil))
      (aset v 0 nil)
      (setq before (nl-ndarray-packed-test--mapped))
      (dotimes (_ 200)
        (nl-ndarray-packed-test--fails (nl-ndarray-packed-from-vector v)))
      (should (< (- (nl-ndarray-packed-test--mapped) before) 80000))
      ;; Control: the measure sees arrays that are kept.
      (let (kept)
        (setq before (nl-ndarray-packed-test--mapped))
        (dotimes (_ 200)
          (push (nl-ndarray-packed-make 100000) kept))
        (should (> (- (nl-ndarray-packed-test--mapped) before) 150000))
        (mapc #'nl-ndarray-packed-free kept)))))

(ert-deftest nl-ndarray-packed-test-vectors-nested ()
  ;; A conversion that starts in the middle of another one, as from a timer.
  (skip-unless (nl-ndarray-packed-available-p))
  (let* ((a (nl-ndarray-packed-range 1 1 20))
         (b (nl-ndarray-packed-range 1000 7 20))
         (plain (symbol-function 'nl-ndarray-packed--peek))
         (inner nil))
    (nl-ndarray-packed-set a 5 -0.0)
    (cl-letf (((symbol-function 'nl-ndarray-packed--peek)
               (lambda (addr i)
                 (unless inner
                   (setq inner t)
                   (setq inner (nl-ndarray-packed-to-vector b)))
                 (funcall plain addr i))))
      (let ((outer (nl-ndarray-packed-to-vector a)))
        (should (vectorp inner))
        (should (= 0 (nl-ndarray-packed-test--differences a outer 0)))
        (should (= 0 (nl-ndarray-packed-test--differences b inner 0)))))
    (should nl-ndarray-packed--scratch)))

(ert-deftest nl-ndarray-packed-byte-instructions ()
  "Byte and word moves, shifts by rcx and conditional moves; bytes read by objdump."
  (should
   (equal (mapconcat (lambda (b) (format "%02x" b))
                     (mapcan (lambda (i) (append (nl-ndarray-packed--encode i 0) nil))
                             '((movzx8 rax (m rsi))
          (movzx8 r9 (m r12 rcx 1 5))
          (movzx8 rdx r10)
          (movzx16 r8 (m rdi nil 1 300))
          (movsx8 rcx (m rbp nil 1 8))
          (movsx16 rbx (m r13 rax 2))
          (movsx32 r11 (m rsp nil 1 8))
          (lea rax (m rdi rsi 4 12))
          (xor rax rbx)
          (xor r9 (m r8))
          (cmovl rax rdx)
          (cmovge r8 r15)
          (cmovle rcx (m rsi))
          (cmovg rdi rax)
          (cmovz rax rbx)
          (cmovnz r14 rbx)
          (shl rax rcx)
          (shr r9 rcx)
          (sar rbx rcx)
          (shl rax 3)
          (shr rdx 1)
          (or rax (m rsi))
          (and r9 (m rdi nil 1 8))
          (mov16 (m rdi rcx 2) rax)
          (mov16 (m r8) r10)
          (idiv rbx)
          (idiv r9)
          (cqo)
          (or rax rbx)
          (and rax 255)
          (js 0)
          (jb 0)
          (jae 0)
          (jbe 0)))
                     "")
          (concat "480fb6064d0fb64c0c05490fb6d24c0fb7872c010000480fbe4d0849"
                  "0fbf5c45004c635c2408488d44b70c4833c34d3308480f4cc24d0f4d"
                  "c7480f4e0e480f4ff8480f44c34c0f45f348d3e049d3e948d3fb48c1"
                  "e00348d1ea480b064c234f086689044f6645891048f7fb49f7f94899"
                  "4809d84825ff0000000f88000000000f82000000000f83000000000f"
                  "8600000000"))))

(provide 'nl-ndarray-packed-test)
;;; nl-ndarray-packed-test.el ends here
