;;; nl-ndarray-random-test.el --- tests of nl-ndarray-random -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-ndarray-random)

(defun nl-ndarray-random-test--l (a) (nl-ndarray-to-list a))

(ert-deftest nl-ndarray-random-test-stream ()
  ;; The values are those of numpy.random.RandomState(0).
  (let ((r (nl-ndarray-random-state 0)))
    (should (equal (nl-ndarray-random-test--l (nl-ndarray-random-sample r 2))
                   '(0.5488135039273248 0.7151893663724195)))
    (should (equal (nl-ndarray-random-test--l (nl-ndarray-random-integers r 0 10 :size 5))
                   '(3 3 7 9 3)))
    (should (equal (nl-ndarray-random-test--l (nl-ndarray-random-normal r :size 2))
                   '(-0.8427240538292873 1.9699244478698945)))
    (should (equal (nl-ndarray-random-test--l (nl-ndarray-random-permutation r 5))
                   '(1 2 3 4 0)))
    (should (equal (nl-ndarray-random-test--l
                    (nl-ndarray-random-choice r 5 :size 3 :replace nil))
                   '(4 0 3)))))

(ert-deftest nl-ndarray-random-test-generator ()
  (let ((a (nl-ndarray-random-state 7))
        (b (nl-ndarray-random-state 7)))
    (should (= (nl-ndarray-random-sample a) (nl-ndarray-random-sample b)))
    (should (/= (nl-ndarray-random-sample a) (nl-ndarray-random-sample a))))
  (should (equal (nl-ndarray-random-test--l
                  (nl-ndarray-random-choice (nl-ndarray-random-state 1) '(5 6 7)
                                            :size 3 :p '(0 1 0)))
                 '(6 6 6)))
  (should (condition-case nil (progn (nl-ndarray-random-state -1) nil)
            (nl-ndarray-error t))))

(provide 'nl-ndarray-random-test)
;;; nl-ndarray-random-test.el ends here
