;;; nl-ndarray-random.el --- MT19937 random numbers -*- lexical-binding: t; -*-

;;; Commentary:

;; The streams are those of numpy.random.RandomState: the same seed gives the
;; same numbers.  A generator is an object; there is no global one.

;;; Code:

(require 'nl-ndarray)
(require 'nl-ndarray-math)

(cl-defstruct (nl-ndarray-rng (:constructor nl-ndarray--rng-make (key pos))
                              (:copier nil))
  key pos has-gauss gauss)

(defun nl-ndarray--mt-init (seed)
  "Return the MT19937 state vector of the 32-bit SEED."
  (let ((key (make-vector 624 0))
        (x seed)
        (i 0))
    (while (< i 624)
      (aset key i x)
      (setq i (1+ i)
            x (logand (+ (* 1812433253 (logxor x (ash x -30))) i) #xffffffff)))
    key))

(defun nl-ndarray--mt-init-array (seeds)
  "Return the MT19937 state vector of the vector SEEDS of 32-bit ints."
  (let ((key (nl-ndarray--mt-init 19650218))
        (n (length seeds))
        (i 1)
        (j 0))
    (dotimes (_ (max 624 n))
      (let ((prev (aref key (1- i))))
        (aset key i (logand (+ (logxor (aref key i)
                                       (* (logxor prev (ash prev -30)) 1664525))
                               (aref seeds j) j)
                            #xffffffff)))
      (setq i (1+ i)
            j (1+ j))
      (when (>= i 624)
        (aset key 0 (aref key 623))
        (setq i 1))
      (when (>= j n)
        (setq j 0)))
    (dotimes (_ 623)
      (let ((prev (aref key (1- i))))
        (aset key i (logand (- (logxor (aref key i)
                                       (* (logxor prev (ash prev -30)) 1566083941))
                               i)
                            #xffffffff)))
      (setq i (1+ i))
      (when (>= i 624)
        (aset key 0 (aref key 623))
        (setq i 1)))
    (aset key 0 #x80000000)
    key))

(defun nl-ndarray-random-state (&optional seed)
  "Return a new generator seeded with SEED.
SEED is an int below 2^32, a list of such ints, or nil for any seed."
  (let ((check (lambda (s)
                 (unless (and (integerp s) (>= s 0) (<= s #xffffffff))
                   (nl-ndarray--error "seed %S is not a 32-bit unsigned int" s))
                 s)))
    (cond ((null seed) (setq seed (logand (random) #xffffffff)))
          ((not (integerp seed))
           (setq seed (vconcat (mapcar check (append seed nil))))
           (when (= (length seed) 0) (nl-ndarray--error "an empty seed"))))
    (nl-ndarray--rng-make (if (integerp seed)
                              (nl-ndarray--mt-init (funcall check seed))
                            (nl-ndarray--mt-init-array seed))
                          624)))

(defun nl-ndarray--mt-mix (key i j k)
  "Renew element I of the state KEY from the elements J and K."
  (let ((y (logior (logand (aref key i) #x80000000)
                   (logand (aref key j) #x7fffffff))))
    (aset key i (logxor (aref key k) (ash y -1) (if (= 0 (logand y 1)) 0 #x9908b0df)))))

(defun nl-ndarray--mt-next (rng)
  "Return the next 32-bit int of the generator RNG."
  (let ((key (nl-ndarray-rng-key rng))
        (pos (nl-ndarray-rng-pos rng)))
    (when (>= pos 624)
      (dotimes (i 227)
        (nl-ndarray--mt-mix key i (1+ i) (+ i 397)))
      (let ((i 227))
        (while (< i 623)
          (nl-ndarray--mt-mix key i (1+ i) (- i 227))
          (setq i (1+ i))))
      (nl-ndarray--mt-mix key 623 0 396)
      (setq pos 0))
    (let ((y (aref key pos)))
      (setf (nl-ndarray-rng-pos rng) (1+ pos))
      (setq y (logxor y (ash y -11))
            y (logxor y (logand (ash y 7) #x9d2c5680))
            y (logxor y (logand (ash y 15) #xefc60000)))
      (logand (logxor y (ash y -18)) #xffffffff))))

(defun nl-ndarray--mt-double (rng)
  "Return the next float in [0, 1) of RNG, made of two draws."
  (let ((a (ash (nl-ndarray--mt-next rng) -5))
        (b (ash (nl-ndarray--mt-next rng) -6)))
    (/ (+ (* a 67108864.0) b) 9007199254740992.0)))

(defun nl-ndarray--mt-interval (rng max)
  "Return an int of RNG from 0 to MAX, by masking and rejection."
  (if (= max 0)
      0
    (let ((mask max)
          (shift 1)
          (value nil))
      (while (< shift 64)
        (setq mask (logior mask (ash mask (- shift)))
              shift (* 2 shift)))
      (while (not value)
        (let ((draw (nl-ndarray--mt-next rng)))
          (when (> max #xffffffff)
            (setq draw (logior (ash draw 32) (nl-ndarray--mt-next rng))))
          (setq draw (logand draw mask))
          (when (<= draw max)
            (setq value draw))))
      value)))

(defun nl-ndarray--mt-gauss (rng)
  "Return the next standard normal float of RNG, by the polar method."
  (if (nl-ndarray-rng-has-gauss rng)
      (progn (setf (nl-ndarray-rng-has-gauss rng) nil)
             (nl-ndarray-rng-gauss rng))
    (let (x1 x2 r2)
      (while (progn
               (setq x1 (- (* 2.0 (nl-ndarray--mt-double rng)) 1.0)
                     x2 (- (* 2.0 (nl-ndarray--mt-double rng)) 1.0)
                     r2 (+ (* x1 x1) (* x2 x2)))
               (or (>= r2 1.0) (= r2 0.0))))
      (let ((f (sqrt (/ (* -2.0 (log r2)) r2))))
        (setf (nl-ndarray-rng-gauss rng) (* f x1)
              (nl-ndarray-rng-has-gauss rng) t)
        (* f x2)))))

(defun nl-ndarray--draw (size type function)
  "Return FUNCTION's value, or an array of shape SIZE of TYPE filled by it."
  (if (null size)
      (funcall function)
    (let* ((shape (nl-ndarray--check-shape size))
           (n (nl-ndarray--product shape))
           (data (make-vector n 0)))
      (dotimes (i n)
        (aset data i (funcall function)))
      (nl-ndarray--make shape type data))))

(defun nl-ndarray-random-sample (rng &optional size)
  "Return a float in [0, 1), or an array of shape SIZE of them."
  (nl-ndarray--draw size 'float (lambda () (nl-ndarray--mt-double rng))))

(cl-defun nl-ndarray-random-uniform (rng &key (low 0.0) (high 1.0) size)
  "Return floats spread evenly from LOW to HIGH."
  (let* ((low (float low))
         (width (- high low)))
    (nl-ndarray--draw size 'float
                      (lambda () (+ low (* width (nl-ndarray--mt-double rng)))))))

(cl-defun nl-ndarray-random-integers (rng low &optional high &key size)
  "Return ints from LOW below HIGH; without HIGH from 0 below LOW."
  (unless high (setq high low low 0))
  (unless (< low high)
    (nl-ndarray--error "no ints from %d below %d" low high))
  (let ((max (- high low 1)))
    (nl-ndarray--draw size 'int
                      (lambda () (+ low (nl-ndarray--mt-interval rng max))))))

(cl-defun nl-ndarray-random-normal (rng &key (loc 0.0) (scale 1.0) size)
  "Return normal floats of mean LOC and standard deviation SCALE."
  (when (< scale 0) (nl-ndarray--error "normal: negative scale"))
  (nl-ndarray--draw size 'float
                    (lambda () (+ loc (* scale (nl-ndarray--mt-gauss rng))))))

(defun nl-ndarray-random-shuffle! (rng a)
  "Shuffle array A in place along its first axis and return it."
  (let* ((shape (nl-ndarray-shape a))
         (data (nl-ndarray-data a)))
    (unless shape (nl-ndarray--error "shuffle: rank 0"))
    (let ((i (1- (car shape)))
          (width (nl-ndarray--product (cdr shape))))
      ;; NumPy draws nothing for an array without elements.
      (while (and (> i 0) (> width 0))
        (let ((j (nl-ndarray--mt-interval rng i)))
          (dotimes (k width)
            (cl-rotatef (aref data (+ (* i width) k)) (aref data (+ (* j width) k)))))
        (setq i (1- i))))
    a))

(defun nl-ndarray-random-permutation (rng x)
  "Return a shuffled copy of array X, or of the ints below the int X."
  (nl-ndarray-random-shuffle!
   rng (if (integerp x)
           (nl-ndarray-arange x)
         (nl-ndarray-copy (nl-ndarray-asarray x)))))

(defun nl-ndarray--cdf (weights)
  "Return the running sums of the float vector WEIGHTS, scaled to end at 1."
  (let* ((n (length weights))
         (out (make-vector n 0.0))
         (sum 0.0))
    ;; A plain running sum, as NumPy's cumsum: the streams must agree.
    (dotimes (i n)
      (setq sum (+ sum (aref weights i)))
      (aset out i sum))
    (dotimes (i n)
      (aset out i (/ (aref out i) sum)))
    out))

(defun nl-ndarray--weighted-distinct (rng weights count)
  "Return COUNT different indices of RNG drawn by the float vector WEIGHTS."
  (let ((weights (copy-sequence weights))
        (taken (make-hash-table))
        (found nil)
        (n 0))
    (while (< n count)
      (let ((draws nil))
        (dotimes (_ (- count n))
          (push (nl-ndarray--mt-double rng) draws))
        (let ((cdf (nl-ndarray--cdf weights)))
          (dolist (x (nreverse draws))
            (let ((i (nl-ndarray--bisect cdf x t)))
              (unless (gethash i taken)
                (puthash i t taken)
                (push i found)
                (setq n (1+ n))))))
        (dolist (i found)
          (aset weights i 0.0))))
    (vconcat (nreverse found))))

(cl-defun nl-ndarray-random-choice (rng a &key size (replace t) p)
  "Return elements drawn from A, an array of one axis or an int (below it).
SIZE is the shape of the result, nil for one element.  Without REPLACE no
element is drawn twice.  P gives the probability of each element."
  (let* ((pool (if (integerp a) nil (nl-ndarray-asarray a)))
         (n (if pool (nl-ndarray-size pool) a))
         (shape (and size (nl-ndarray--check-shape size)))
         (count (nl-ndarray--product shape))
         (weights (and p (nl-ndarray-data (nl-ndarray-asarray p 'float))))
         indices)
    (when (and pool (/= (nl-ndarray-rank pool) 1))
      (nl-ndarray--error "choice: the array must have one axis"))
    (unless (or (> n 0) (and (= n 0) (= count 0)))
      (nl-ndarray--error "choice: nothing to draw from"))
    (when weights
      (unless (= (length weights) n)
        (nl-ndarray--error "choice: %d probabilities for %d elements" (length weights) n))
      (dotimes (i n)
        (unless (>= (aref weights i) 0.0)
          (nl-ndarray--error "choice: a probability below 0")))
      (unless (< (abs (- (nl-ndarray--sum-float weights) 1.0)) 1.5e-8)
        (nl-ndarray--error "choice: the probabilities do not sum to 1")))
    (unless (or replace (<= count n))
      (nl-ndarray--error "choice: %d distinct elements out of %d" count n))
    (cond
     ;; NumPy permutes the pool even to draw nothing without replacement.
     ((and replace weights)
      (let ((cdf (nl-ndarray--cdf weights)))
        (setq indices (make-vector count 0))
        (dotimes (i count)
          (aset indices i (nl-ndarray--bisect cdf (nl-ndarray--mt-double rng) t)))))
     (replace
      (setq indices (make-vector count 0))
      (dotimes (i count)
        (aset indices i (nl-ndarray--mt-interval rng (1- n)))))
     (weights
      (unless (<= count (cl-count-if (lambda (x) (> x 0)) weights))
        (nl-ndarray--error "choice: too few probabilities above 0"))
      (setq indices (nl-ndarray--weighted-distinct rng weights count)))
     (t
      (setq indices (nl-ndarray--lane
                     (nl-ndarray-data (nl-ndarray-random-permutation rng n)) 0 count))))
    (let ((out (if pool
                   (let ((data (nl-ndarray-data pool))
                         (v (make-vector count 0)))
                     (dotimes (i count)
                       (aset v i (aref data (aref indices i))))
                     v)
                 indices)))
      (if size
          (nl-ndarray--make shape (if pool (nl-ndarray-type pool) 'int) out)
        (aref out 0)))))

(provide 'nl-ndarray-random)
;;; nl-ndarray-random.el ends here
