;;; nl-ndarray-io-test.el --- tests of nl-ndarray-io -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-ndarray-io)

(defun nl-ndarray-io-test--round (a &rest keys)
  (should (nl-ndarray-equal
           a (nl-ndarray-from-npy-string (apply #'nl-ndarray-to-npy-string a keys)))))

(ert-deftest nl-ndarray-io-test-npy ()
  (dolist (a (list (nl-ndarray-from '((1.5 -0.0 0.1) (1.0e+INF 0.0e+NaN 5e-324)))
                   (nl-ndarray-from (list (- (expt 2 63)) (1- (expt 2 63)) -1))
                   (nl-ndarray-from '((t :false) (:false t)))
                   (nl-ndarray-from 2.5)
                   (nl-ndarray-zeros '(0 3))))
    (nl-ndarray-io-test--round a)
    (nl-ndarray-io-test--round a :big-endian t :fortran-order t))
  (let ((file (make-temp-file "nl-ndarray" nil ".npy"))
        (a (nl-ndarray-reshape (nl-ndarray-arange 6) 2 3)))
    (unwind-protect
        (progn (nl-ndarray-save-npy file a :fortran-order t)
               (should (nl-ndarray-equal a (nl-ndarray-load-npy file))))
      (delete-file file)))
  (should (condition-case nil (progn (nl-ndarray-from-npy-string "not an array") nil)
            (nl-ndarray-error t)))
  (should (condition-case nil (progn (nl-ndarray-to-npy-string (expt 2 63)) nil)
            (nl-ndarray-error t))))

(ert-deftest nl-ndarray-io-test-text ()
  (let ((file (make-temp-file "nl-ndarray" nil ".txt"))
        (a (nl-ndarray-from '((1.5 2.0) (0.0e+NaN -1.0e+INF)))))
    (unwind-protect
        (progn
          (nl-ndarray-save-text file a :delimiter ",")
          (should (nl-ndarray-equal a (nl-ndarray-load-text file :delimiter ",")))
          (write-region "# head\n1 2.\n\n.5 1e3 # note\n" nil file nil 'silent)
          (should (nl-ndarray-equal (nl-ndarray-from '((1.0 2.0) (0.5 1000.0)))
                                    (nl-ndarray-load-text file))))
      (delete-file file))))

(ert-deftest nl-ndarray-io-test-frames ()
  ;; The second branch runs where the package nl-dataframe is on the path.
  (if (not (require 'nl-dataframe nil t))
      (should (condition-case nil (progn (nl-ndarray-from-column nil "a") nil)
                (nl-ndarray-error t)))
    (let* ((frame (nl-dataframe-make "a" '(1 2 nil) "b" '(t :false t)))
           (matrix (nl-ndarray-from-frame frame))
           (back (nl-ndarray-to-frame matrix '("a" "b") :nan-missing t)))
      (should (equal (nl-ndarray-shape matrix) '(3 2)))
      (should (isnan (nl-ndarray-ref matrix 2 0)))
      (should (equal (nl-ndarray-to-column (nl-ndarray-from-column frame "b")) [t :false t]))
      (should (equal (nl-dataframe-column back "a") [1.0 2.0 nil])))))

(provide 'nl-ndarray-io-test)
;;; nl-ndarray-io-test.el ends here
