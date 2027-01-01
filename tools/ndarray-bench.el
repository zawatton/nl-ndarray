;;; ndarray-bench.el --- times of nl-ndarray -*- lexical-binding: t; -*-

;; nelisp -Q --batch -L packages/nl-ndarray/src -l tools/ndarray-bench.el
;; The limits are those of docs/DESIGN-ndarray.org on the development machine.

(require 'nl-ndarray-math)
(require 'nl-ndarray-linalg)
(require 'nl-ndarray-random)

(defmacro ndarray-bench--time (name limit &rest body)
  (declare (indent 2))
  `(let ((start (float-time)))
     ,@body
     (let ((seconds (- (float-time) start)))
       (princ (format "%-34s %7.3f s  %s\n" ,name seconds
                      (if ,limit (format "(limit %.1f s%s)" ,limit
                                         (if (> seconds ,limit) ", OVER" ""))
                        ""))))))

(let* ((rng (nl-ndarray-random-state 1))
       (n 1000000)
       (a (nl-ndarray-random-sample rng n))
       (b (nl-ndarray-random-sample rng n))
       (m (nl-ndarray-random-sample rng '(100 100)))
       (k (nl-ndarray-random-sample rng '(100 100)))
       (v (nl-ndarray-random-sample rng 100)))
  (ndarray-bench--time "sum of 1,000,000 floats" 0.3 (nl-ndarray-sum a))
  (ndarray-bench--time "sum of two arrays of 1,000,000" 0.6 (nl-ndarray-add a b))
  (ndarray-bench--time "product of 100 x 100 matrices" 0.5 (nl-ndarray-matmul m k))
  (ndarray-bench--time "solving 100 equations" 1.0 (nl-ndarray-solve m v))
  (ndarray-bench--time "mean, std of 1,000,000" nil (nl-ndarray-mean a) (nl-ndarray-std a))
  (ndarray-bench--time "sort of 100,000" nil
    (nl-ndarray-sort (nl-ndarray-index a (nl-ndarray-range 0 100000))))
  (ndarray-bench--time "svd of 100 x 100" nil (nl-ndarray-svd m))
  (ndarray-bench--time "eigh of 100 x 100" nil
    (nl-ndarray-eigh (nl-ndarray-add m (nl-ndarray-transpose m))))
  (ndarray-bench--time "100,000 normal numbers" nil
    (nl-ndarray-random-normal rng :size 100000)))

;;; ndarray-bench.el ends here
