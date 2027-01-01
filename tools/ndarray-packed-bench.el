;;; ndarray-packed-bench.el --- times of packed arrays -*- lexical-binding: t; -*-

;; nelisp --batch -L packages/nl-ndarray/src -l tools/ndarray-packed-bench.el
;; Times are the best of a few runs, in milliseconds.

(require 'bytecomp)
(require 'nl-ndarray-math)
(require 'nl-ndarray-linalg)
(require 'nl-ndarray-packed)

(defun pb-time (runs f)
  (let ((best 1.0e+INF))
    (dotimes (_ runs)
      (let ((t0 (float-time)))
        (funcall f)
        (setq best (min best (* 1000 (- (float-time) t0))))))
    best))

(defun pb-add (a b n)
  (let ((o (make-vector n 0.0)) (i 0))
    (while (< i n) (aset o i (+ (aref a i) (aref b i))) (setq i (1+ i)))
    o))
(defun pb-mix (a b k m n)
  (let ((o (make-vector n 0.0)) (i 0))
    (while (< i n)
      (aset o i (+ (* (aref a i) k) (* (aref b i) m)))
      (setq i (1+ i)))
    o))
(defun pb-sum (a n)
  (let ((s 0.0) (i 0))
    (while (< i n) (setq s (+ s (aref a i)) i (1+ i)))
    s))
(defun pb-matmul (a b m k n)
  (let ((o (make-vector (* m n) 0.0)))
    (dotimes (i m)
      (dotimes (p k)
        (let ((x (aref a (+ (* i k) p))))
          (dotimes (j n)
            (let ((at (+ (* i n) j)))
              (aset o at (+ (aref o at) (* x (aref b (+ (* p n) j))))))))))
    o))

(mapc #'byte-compile '(pb-add pb-mix pb-sum pb-matmul))

(defun pb-row (what packed lisp library)
  (princ (format "%-24s packed %9.3f   compiled loop %9.2f   nl-ndarray %9.2f\n"
                 what packed lisp library)))

(unless (nl-ndarray-packed-available-p)
  (error "packed arrays are not native here; nothing to compare"))

(dolist (n '(100000 1000000))
  (let* ((runs (if (< n 500000) 3 1))
         (u (make-vector n 0.0))
         (v (make-vector n 0.0)))
    (dotimes (i n)
      (aset u i (* i 0.5))
      (aset v i (- 3.0 (* i 0.25))))
    (let ((a (nl-ndarray-packed-range 0 0.5 n))
          (b (nl-ndarray-packed-range 3 -0.25 n))
          (out (nl-ndarray-packed-make n))
          (fused (nl-ndarray-packed-compile '(a b k m) '(+ (* a k) (* b m))))
          (na (nl-ndarray-make (list n) u))
          (nb (nl-ndarray-make (list n) v)))
      (funcall fused a b 2.5 -0.75)
      (princ (format "%d elements\n" n))
      (pb-row "add" (pb-time 9 (lambda () (nl-ndarray-packed-add a b out)))
              (pb-time runs (lambda () (pb-add u v n)))
              (pb-time runs (lambda () (nl-ndarray-add na nb))))
      (pb-row "a*k+b*m (fused)"
              (pb-time 5 (lambda () (nl-ndarray-packed-free
                                     (funcall fused a b 2.5 -0.75))))
              (pb-time runs (lambda () (pb-mix u v 2.5 -0.75 n)))
              (pb-time 1 (lambda () (nl-ndarray-add (nl-ndarray-mul na 2.5)
                                                    (nl-ndarray-mul nb -0.75)))))
      (princ (format "%-24s packed %9.3f\n" "  same, into an array"
                     (pb-time 9 (lambda () (funcall fused a b 2.5 -0.75 out)))))
      (pb-row "sum" (pb-time 9 (lambda () (nl-ndarray-packed-sum a)))
              (pb-time runs (lambda () (pb-sum u n)))
              (pb-time 1 (lambda () (nl-ndarray-sum na))))
      (mapc #'nl-ndarray-packed-free (list a b out)))))

(let* ((d 200)
       (u (make-vector (* d d) 0.0))
       (v (make-vector (* d d) 0.0)))
  (dotimes (i (* d d))
    (aset u i (/ (% i 17) 8.0))
    (aset v i (/ (% i 23) 16.0)))
  (let ((a (nl-ndarray-packed-from-vector u))
        (b (nl-ndarray-packed-from-vector v))
        (na (nl-ndarray-make (list d d) u))
        (nb (nl-ndarray-make (list d d) v)))
    (princ "200x200 matrix product\n")
    (pb-row "matmul"
            (pb-time 3 (lambda () (nl-ndarray-packed-free
                                   (nl-ndarray-packed-matmul a b d d d))))
            (pb-time 1 (lambda () (pb-matmul u v d d d)))
            (pb-time 1 (lambda () (nl-ndarray-matmul na nb))))))
;; Lisp vectors in and out, first with the package as loaded, then compiled.
(defun pb-vectors (how)
  (let* ((n 100000)
         (v (make-vector n 0.0))
         (a nil))
    (dotimes (i n)
      (aset v i (- (* i 0.3) 1000.0)))
    (setq a (nl-ndarray-packed-from-vector v))
    (princ (format "%-9s from-vector %6.0f ns a value   to-vector %6.0f ns a value\n"
                   how
                   (/ (* 1e6 (pb-time 5 (lambda ()
                                          (nl-ndarray-packed-free
                                           (nl-ndarray-packed-from-vector v)))))
                      n)
                   (/ (* 1e6 (pb-time 5 (lambda ()
                                          (nl-ndarray-packed-to-vector a))))
                      n)))
    (nl-ndarray-packed-free a)))

(pb-vectors "loaded")
(dolist (f '(nl-ndarray-packed-from-vector nl-ndarray-packed-to-vector
             nl-ndarray-packed-copy-to-vector nl-ndarray-packed--fill-from
             nl-ndarray-packed--read))
  (when (fboundp f) (byte-compile f)))
(pb-vectors "compiled")

;;; ndarray-packed-bench.el ends here
