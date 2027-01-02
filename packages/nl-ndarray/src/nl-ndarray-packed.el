;;; nl-ndarray-packed.el --- packed double arrays with AVX2 code -*- lexical-binding: t; -*-

;;; Commentary:

;; A packed array is a flat vector of doubles.  On NeLisp for x86-64 Linux with
;; AVX2 the elements lie packed in mapped memory and are computed by machine
;; code that this file assembles itself.  Everywhere else, and when
;; `nl-ndarray-packed-force-lisp' is non-nil, the object holds an ordinary
;; vector and the same functions work in plain Lisp.
;;
;; + - * / sqrt abs and fused expressions give exactly the bits of the same
;; Lisp double operations (no fused multiply-add).  `-sum' and `-dot' add in
;; four lanes (element I goes to lane I mod 4) and combine them as
;; (l0 + l2) + (l1 + l3), in both implementations.  `-min' and `-max' return
;; the quiet NaN 0.0e+NaN when any element is NaN, and treat -0.0 as smaller
;; than 0.0.  The Lisp implementation cannot keep signaling NaNs in
;; `-from-bytes' and `-to-bytes'.
;;
;; Memory: every native array is a mapping of its own (at least one page).
;; NeLisp does not run finalizers, so a native array is released only by
;; `nl-ndarray-packed-free'.  Lisp arrays are collected as usual.
;;
;; `nl-ndarray-packed-force-lisp' decides the kind of the arrays made while it
;; is set; operations on mixed kinds run in Lisp.  Errors are
;; `nl-ndarray-error'.  The code is not reentrant, except that the conversions
;; from and to Lisp vectors may nest.

;;; Code:

(require 'cl-lib)
(require 'nl-ndarray)

;; NeLisp primitives; only reached when `nl-ndarray-packed-available-p'.
(declare-function syscall-direct "ext:nelisp")
(declare-function ptr-call "ext:nelisp")
(declare-function ptr-call-typed "ext:nelisp")
(declare-function ptr-read-bytes "ext:nelisp")
(declare-function ptr-read-u64 "ext:nelisp")
(declare-function ptr-write-bytes "ext:nelisp")
(declare-function ptr-write-u64 "ext:nelisp")

(defvar nl-ndarray-packed-force-lisp nil
  "When non-nil, new packed arrays hold an ordinary Lisp vector.")

;; ADDR is nil for a Lisp array; VEC is nil for a native one.
(cl-defstruct (nl-ndarray-packed (:constructor nl-ndarray-packed--make)
                                 (:copier nil))
  addr len cap bytes vec freed)

;;;; Assembler

;; Operands: integer registers are symbols, vector registers are (y N) or
;; (x N), memory is (m BASE INDEX SCALE DISP), immediates are integers.
;; A keyword in a program is a label.

(defconst nl-ndarray-packed--regs
  '((rax . 0) (rcx . 1) (rdx . 2) (rbx . 3) (rsp . 4) (rbp . 5) (rsi . 6)
    (rdi . 7) (r8 . 8) (r9 . 9) (r10 . 10) (r11 . 11) (r12 . 12)
    (r13 . 13) (r14 . 14) (r15 . 15)))

(defun nl-ndarray-packed--reg (x)
  (cond ((symbolp x) (or (cdr (assq x nl-ndarray-packed--regs))
                         (error "unknown register %S" x)))
        ((memq (car x) '(x y)) (nth 1 x))
        (t (error "not a register: %S" x))))

(defun nl-ndarray-packed--le (value count)
  "Return COUNT little-endian bytes of the integer VALUE."
  (let (out)
    (dotimes (i count)
      (push (logand (ash value (* -8 i)) 255) out))
    (nreverse out)))

(defun nl-ndarray-packed--modrm (reg rm)
  "Return (X B . BYTES): ModRM, SIB and displacement for REG and RM."
  (if (and (consp rm) (eq (car rm) 'm))
      (let* ((base (nl-ndarray-packed--reg (nth 1 rm)))
             (index (and (nth 2 rm) (nl-ndarray-packed--reg (nth 2 rm))))
             (scale (or (nth 3 rm) 1))
             (disp (or (nth 4 rm) 0))
             (mod (cond ((and (= disp 0) (/= (logand base 7) 5)) 0)
                        ((and (>= disp -128) (<= disp 127)) 1)
                        (t 2)))
             (sib (or index (= (logand base 7) 4))))
        (cons (if index (ash index -3) 0)
              (cons (ash base -3)
                    (append
                     (list (logior (ash mod 6) (ash (logand reg 7) 3)
                                   (if sib 4 (logand base 7))))
                     (and sib
                          (list (logior (ash (cdr (assq scale '((1 . 0) (2 . 1)
                                                                (4 . 2) (8 . 3))))
                                             6)
                                        (ash (if index (logand index 7) 4) 3)
                                        (logand base 7))))
                     (cond ((= mod 1) (nl-ndarray-packed--le disp 1))
                           ((= mod 2) (nl-ndarray-packed--le disp 4)))))))
    (let ((n (nl-ndarray-packed--reg rm)))
      (cons 0 (cons (ash n -3)
                    (list (logior #xc0 (ash (logand reg 7) 3) (logand n 7))))))))

(defun nl-ndarray-packed--vex (map pp l reg vvvv rm opcode &optional imm)
  "Encode one VEX instruction; VVVV is 0 when unused."
  (let* ((enc (nl-ndarray-packed--modrm reg rm))
         (x (car enc))
         (b (cadr enc))
         (r (ash reg -3))
         (low (logior (ash (logand (lognot vvvv) 15) 3) (ash l 2) pp)))
    (append (if (and (= x 0) (= b 0) (= map 1))
                (list #xc5 (logior (ash (- 1 r) 7) low))
              (list #xc4 (logior (ash (- 1 r) 7) (ash (- 1 x) 6)
                                 (ash (- 1 b) 5) map)
                    low))
            (list opcode) (cddr enc) (and imm (list (logand imm 255))))))

(defun nl-ndarray-packed--rex (opcode reg rm &optional wide)
  "Encode a legacy instruction with OPCODE bytes; WIDE nil means 32 bits."
  (let* ((enc (nl-ndarray-packed--modrm reg rm))
         (rex (logior (if wide 8 0) (ash (ash reg -3) 2) (ash (car enc) 1)
                      (cadr enc))))
    (append (and (/= rex 0) (list (logior #x40 rex))) opcode (cddr enc))))

(defconst nl-ndarray-packed--arith
  ;; MNEMONIC opcode pp
  '((vaddpd #x58 1) (vmulpd #x59 1) (vsubpd #x5c 1) (vminpd #x5d 1)
    (vdivpd #x5e 1) (vmaxpd #x5f 1) (vandpd #x54 1) (vandnpd #x55 1)
    (vorpd #x56 1) (vxorpd #x57 1) (vunpckhpd #x15 1) (vhaddpd #x7c 1)
    (vaddsd #x58 3) (vmulsd #x59 3)))

(defconst nl-ndarray-packed--jumps
  '((jmp #xe9) (jl #x0f #x8c) (jge #x0f #x8d) (jle #x0f #x8e) (jg #x0f #x8f)
    (jz #x0f #x84) (jnz #x0f #x85) (ja #x0f #x87) (jns #x0f #x89)
    (js #x0f #x88) (jb #x0f #x82) (jae #x0f #x83) (jbe #x0f #x86)))

(defconst nl-ndarray-packed--loads
  ;; MNEMONIC opcode: REGISTER, then a register or memory; 64 bits wide.
  '((movzx8 #x0f #xb6) (movzx16 #x0f #xb7) (movsx8 #x0f #xbe)
    (movsx16 #x0f #xbf) (movsx32 #x63) (lea #x8d) (xor #x33)
    (cmovl #x0f #x4c) (cmovge #x0f #x4d) (cmovle #x0f #x4e)
    (cmovg #x0f #x4f) (cmovz #x0f #x44) (cmovnz #x0f #x45)))

(defconst nl-ndarray-packed--immediate
  ;; MNEMONIC ModRM-digit short-opcode-for-rax
  '((add 0 #x05) (and 4 #x25) (sub 5 #x2d) (cmp 7 #x3d)))

(defun nl-ndarray-packed--encode (ins &optional rel)
  "Return the bytes of the instruction INS; REL is the jump displacement."
  (let* ((op (car ins))
         (a (nth 1 ins))
         (b (nth 2 ins))
         (c (nth 3 ins))
         (d (nth 4 ins))
         (arith (assq op nl-ndarray-packed--arith))
         (jump (assq op nl-ndarray-packed--jumps))
         (reg #'nl-ndarray-packed--reg)
         (len (lambda (v) (if (eq (car-safe v) 'y) 1 0))))
    (cond
     (arith (nl-ndarray-packed--vex 1 (nth 2 arith) (funcall len a)
                                    (funcall reg a) (funcall reg b) c (nth 1 arith)))
     (jump (append (cdr jump) (nl-ndarray-packed--le (or rel 0) 4)))
     ((memq op '(vmovupd vmovsd))
      (let ((pp (if (eq op 'vmovupd) 1 3))
            (store (eq (car-safe a) 'm)))
        (nl-ndarray-packed--vex 1 pp (funcall len (if store b a))
                                (funcall reg (if store b a)) 0
                                (if store a b) (if store #x11 #x10))))
     ((eq op 'vsqrtpd)
      (nl-ndarray-packed--vex 1 1 (funcall len a) (funcall reg a) 0 b #x51))
     ((eq op 'vcmppd)
      (nl-ndarray-packed--vex 1 1 (funcall len a) (funcall reg a) (funcall reg b)
                              c #xc2 d))
     ((eq op 'vbroadcastsd)
      (nl-ndarray-packed--vex 2 1 1 (funcall reg a) 0 b #x19))
     ((eq op 'vblendvpd)
      (nl-ndarray-packed--vex 3 1 (funcall len a) (funcall reg a) (funcall reg b)
                              c #x4b (ash (funcall reg d) 4)))
     ((eq op 'vextractf128)
      (nl-ndarray-packed--vex 3 1 1 (funcall reg b) 0 a #x19 c))
     ((eq op 'vzeroupper) (list #xc5 #xf8 #x77))
     ((eq op 'ret) (list #xc3))
     ((eq op 'xor32)
      (nl-ndarray-packed--rex '(#x31) (funcall reg b) a))
     ((eq op 'mov)
      (if (eq (car-safe b) 'm)
          (nl-ndarray-packed--rex '(#x8b) (funcall reg a) b t)
        (nl-ndarray-packed--rex '(#x89) (funcall reg b) a t)))
     ((eq op 'movabs)
      (let ((n (funcall reg a)))
        (append (list (logior #x48 (ash n -3)) (+ #xb8 (logand n 7)))
                (nl-ndarray-packed--le b 8))))
     ((eq op 'mov8)
      ;; One byte to memory; only al..bl and r8b and up need no bare REX.
      (if (integerp b)
          (append (nl-ndarray-packed--rex '(#xc6) 0 a) (list (logand b 255)))
        (let ((n (funcall reg b)))
          (unless (or (< n 4) (>= n 8)) (error "no byte form of %S" b))
          (nl-ndarray-packed--rex '(#x88) n a))))
     ;; 32-bit loads (zero extended) and stores.
     ((eq op 'mov32)
      (if (eq (car-safe b) 'm)
          (nl-ndarray-packed--rex '(#x8b) (funcall reg a) b)
        (nl-ndarray-packed--rex '(#x89) (funcall reg b) a)))
     ((memq op '(push pop))
      (let ((n (funcall reg a)))
        (append (and (>= n 8) (list #x41))
                (list (+ (if (eq op 'push) #x50 #x58) (logand n 7))))))
     ((eq op 'imul)
      (nl-ndarray-packed--rex '(#x0f #xaf) (funcall reg a) b t))
     ((eq op 'div) (nl-ndarray-packed--rex '(#xf7) 6 a t))
     ((memq op '(shl shr sar))
      (let ((digit (cdr (assq op '((shl . 4) (shr . 5) (sar . 7))))))
        ;; A shift by one has its own, shorter form.
        (if (memq b '(1 rcx))           ; by rcx: its low six bits
            (nl-ndarray-packed--rex (if (eq b 1) '(#xd1) '(#xd3)) digit a t)
          (append (nl-ndarray-packed--rex '(#xc1) digit a t)
                  (list (logand b 255))))))
     ((and (eq op 'sub) (not (integerp b)))
      (if (eq (car-safe b) 'm)
          (nl-ndarray-packed--rex '(#x2b) (funcall reg a) b t)
        (nl-ndarray-packed--rex '(#x29) (funcall reg b) a t)))
     ((eq op 'neg) (nl-ndarray-packed--rex '(#xf7) 3 a t))
     ((assq op nl-ndarray-packed--loads)
      (nl-ndarray-packed--rex (cdr (assq op nl-ndarray-packed--loads))
                              (funcall reg a) b t))
     ((and (memq op '(or and)) (eq (car-safe b) 'm))
      (nl-ndarray-packed--rex (if (eq op 'or) '(#x0b) '(#x23))
                              (funcall reg a) b t))
     ((eq op 'mov16)                    ; to memory only
      (cons #x66 (nl-ndarray-packed--rex '(#x89) (funcall reg b) a)))
     ((eq op 'idiv) (nl-ndarray-packed--rex '(#xf7) 7 a t))
     ((eq op 'cqo) (list #x48 #x99))
     ((eq op 'or) (nl-ndarray-packed--rex '(#x09) (funcall reg b) a t))
     ((memq op '(add sub cmp and))
      (cond ((integerp b)
             (let* ((form (cdr (assq op nl-ndarray-packed--immediate)))
                    (digit (nth 0 form)))
               (cond ((and (>= b -128) (<= b 127))
                      (append (nl-ndarray-packed--rex '(#x83) digit a t)
                              (list (logand b 255))))
                     ((eq a 'rax)
                      (append (list #x48 (nth 1 form))
                              (nl-ndarray-packed--le b 4)))
                     (t (append (nl-ndarray-packed--rex '(#x81) digit a t)
                                (nl-ndarray-packed--le b 4))))))
            ((eq op 'and)
             (nl-ndarray-packed--rex '(#x21) (funcall reg b) a t))
            ((eq (car-safe b) 'm)
             (nl-ndarray-packed--rex (list (if (eq op 'add) #x03 #x3b))
                                     (funcall reg a) b t))
            (t (nl-ndarray-packed--rex (list (if (eq op 'add) #x01 #x39))
                                       (funcall reg b) a t))))
     ((eq op 'test) (nl-ndarray-packed--rex '(#x85) (funcall reg b) a t))
     (t (error "unknown instruction %S" ins)))))

(defun nl-ndarray-packed--layout (program)
  "Return (INSTRUCTION . BYTES) for every instruction of PROGRAM."
  (let ((pos 0) labels items)
    (dolist (ins program)
      (if (keywordp ins)
          (push (cons ins pos) labels)
        (let ((size (length (nl-ndarray-packed--encode ins 0))))
          (setq pos (+ pos size))
          (push (cons ins pos) items))))
    (mapcar (lambda (item)
              (let* ((ins (car item))
                     (rel (and (assq (car ins) nl-ndarray-packed--jumps)
                               (- (cdr (assq (nth 1 ins) labels)) (cdr item)))))
                (cons (if rel (list (car ins) rel) ins)
                      (nl-ndarray-packed--encode ins rel))))
            (nreverse items))))

(defun nl-ndarray-packed--assemble (program)
  "Return the machine code of PROGRAM as a list of bytes."
  (apply #'append (mapcar #'cdr (nl-ndarray-packed--layout program))))

;;;; Kernels

;; The `split' kernel turns doubles into an integer and a byte each, which the
;; interpreter can combine far faster than it can fetch a double:
;;   value = (integer - 2^53) * 2^(byte + 853 - 1075)
;; 1075 is the exponent bias plus the 52 mantissa bits.  The byte is the biased
;; exponent less 853 and the integer is the signed 53-bit mantissa plus 2^53
;; (never negative).  +0.0 has byte 0 and integer 2^53.  Byte 255 marks the
;; values that are read one at a time: -0.0, infinities, NaN, subnormals and
;; exponents outside 853..1107.
(defconst nl-ndarray-packed--min-exponent 853)
(defconst nl-ndarray-packed--exponent-offset 1075)
(defconst nl-ndarray-packed--2^52 #x10000000000000)
(defconst nl-ndarray-packed--2^53 #x20000000000000)
(defconst nl-ndarray-packed--other 255)

(defconst nl-ndarray-packed--kernels
  `((get (vmovsd (x 0) (m rdi rsi 8)) (ret))
    (set (vmovsd (m rdi rsi 8) (x 0)) (xor32 rax rax) (ret))
    ;; xmm0..xmm3 values, rdi dst, rsi index
    (put4 (vmovsd (m rdi rsi 8) (x 0))
          (vmovsd (m rdi rsi 8 8) (x 1))
          (vmovsd (m rdi rsi 8 16) (x 2))
          (vmovsd (m rdi rsi 8 24) (x 3))
          (xor32 rax rax) (ret))
    ;; rdi doubles, rsi integers out, rdx bytes out, rcx count
    (split (test rcx rcx) (jle :done)
           (movabs r8 ,nl-ndarray-packed--2^52)
           (movabs r9 ,(1- nl-ndarray-packed--2^52))
           (movabs r11 ,nl-ndarray-packed--2^53)
           :top
           (mov rax (m rdi))
           (mov r10 rax)
           (test rax rax) (jz :zero)
           (shr r10 52)
           (and r10 #x7ff)
           (sub r10 ,nl-ndarray-packed--min-exponent)
           ;; Unsigned: exponents below the minimum wrap to large numbers.
           (cmp r10 ,(1- nl-ndarray-packed--other)) (ja :other)
           (mov8 (m rdx) r10)
           (mov r10 rax)
           (and rax r9)
           (or rax r8)
           (test r10 r10) (jns :positive)
           (neg rax)
           :positive
           (add rax r11)
           (mov (m rsi) rax)
           (jmp :next)
           :zero
           (mov8 (m rdx) 0)
           (mov (m rsi) r11)
           (jmp :next)
           :other
           (mov8 (m rdx) ,nl-ndarray-packed--other)
           :next
           (add rdi 8) (add rsi 8) (add rdx 1)
           (sub rcx 1) (jnz :top)
           :done
           (xor32 rax rax) (ret))
    ;; rdi a, rsi bytes
    (sum (vxorpd (y 0) (y 0) (y 0))
         (xor32 rax rax) (cmp rax rsi) (jge :end)
         :top
         (vaddpd (y 0) (y 0) (m rdi rax))
         (add rax 32) (cmp rax rsi) (jl :top)
         :end
         (vextractf128 (x 1) (y 0) 1)
         (vaddpd (x 0) (x 0) (x 1))
         (vhaddpd (x 0) (x 0) (x 0))
         (vzeroupper) (ret))
    ;; rdi a, rsi b, rdx bytes
    (dot (vxorpd (y 0) (y 0) (y 0))
         (xor32 rax rax) (cmp rax rdx) (jge :end)
         :top
         (vmovupd (y 1) (m rdi rax))
         (vmulpd (y 1) (y 1) (m rsi rax))
         (vaddpd (y 0) (y 0) (y 1))
         (add rax 32) (cmp rax rdx) (jl :top)
         :end
         (vextractf128 (x 1) (y 0) 1)
         (vaddpd (x 0) (x 0) (x 1))
         (vhaddpd (x 0) (x 0) (x 0))
         (vzeroupper) (ret))
    ;; xmm0 initial value, rdi a, rsi bytes; NaN result when any element is.
    ;; Both operand orders are combined with or/and so that -0.0 < 0.0.
    (min (vbroadcastsd (y 0) (x 0))
         (vxorpd (y 2) (y 2) (y 2))
         (xor32 rax rax) (cmp rax rsi) (jge :end)
         :top
         (vmovupd (y 1) (m rdi rax))
         (vcmppd (y 3) (y 1) (y 1) 3)
         (vorpd (y 2) (y 2) (y 3))
         (vminpd (y 3) (y 0) (y 1))
         (vminpd (y 0) (y 1) (y 0))
         (vorpd (y 0) (y 0) (y 3))
         (add rax 32) (cmp rax rsi) (jl :top)
         :end
         (vextractf128 (x 1) (y 0) 1)
         (vminpd (x 3) (x 0) (x 1))
         (vminpd (x 0) (x 1) (x 0))
         (vorpd (x 0) (x 0) (x 3))
         (vunpckhpd (x 1) (x 0) (x 0))
         (vminpd (x 3) (x 0) (x 1))
         (vminpd (x 0) (x 1) (x 0))
         (vorpd (x 0) (x 0) (x 3))
         (vextractf128 (x 3) (y 2) 1)
         (vorpd (x 2) (x 2) (x 3))
         (vunpckhpd (x 3) (x 2) (x 2))
         (vorpd (x 2) (x 2) (x 3))
         (vorpd (x 0) (x 0) (x 2))
         (vzeroupper) (ret))
    (max (vbroadcastsd (y 0) (x 0))
         (vxorpd (y 2) (y 2) (y 2))
         (xor32 rax rax) (cmp rax rsi) (jge :end)
         :top
         (vmovupd (y 1) (m rdi rax))
         (vcmppd (y 3) (y 1) (y 1) 3)
         (vorpd (y 2) (y 2) (y 3))
         (vmaxpd (y 3) (y 0) (y 1))
         (vmaxpd (y 0) (y 1) (y 0))
         (vandpd (y 0) (y 0) (y 3))
         (add rax 32) (cmp rax rsi) (jl :top)
         :end
         (vextractf128 (x 1) (y 0) 1)
         (vmaxpd (x 3) (x 0) (x 1))
         (vmaxpd (x 0) (x 1) (x 0))
         (vandpd (x 0) (x 0) (x 3))
         (vunpckhpd (x 1) (x 0) (x 0))
         (vmaxpd (x 3) (x 0) (x 1))
         (vmaxpd (x 0) (x 1) (x 0))
         (vandpd (x 0) (x 0) (x 3))
         (vextractf128 (x 3) (y 2) 1)
         (vorpd (x 2) (x 2) (x 3))
         (vunpckhpd (x 3) (x 2) (x 2))
         (vorpd (x 2) (x 2) (x 3))
         (vorpd (x 0) (x 0) (x 2))
         (vzeroupper) (ret))
    ;; xmm0 start, xmm1 step, rdi dst, rsi bytes, rdx -> 0.0 1.0 2.0 3.0 4.0
    (range (vbroadcastsd (y 4) (x 0))
           (vbroadcastsd (y 5) (x 1))
           (vmovupd (y 0) (m rdx))
           (vbroadcastsd (y 1) (m rdx nil 1 32))
           (xor32 rax rax) (cmp rax rsi) (jge :end)
           :top
           (vmulpd (y 2) (y 0) (y 5))
           (vaddpd (y 2) (y 4) (y 2))
           (vmovupd (m rdi rax) (y 2))
           (vaddpd (y 0) (y 0) (y 1))
           (add rax 32) (cmp rax rsi) (jl :top)
           :end
           (vzeroupper) (ret))
    ;; rdi C, rsi A, rdx B, rcx m, r8 -> k, n, n rounded down to 4, n*8, k*8
    (matmul (test rcx rcx) (jle :done)
            :row
            (xor32 r10 r10)
            (mov r9 rdx)
            :p
            (cmp r10 (m r8)) (jge :pend)
            (vbroadcastsd (y 0) (m rsi r10 8))
            (xor32 rax rax)
            :vec
            (cmp rax (m r8 nil 1 16)) (jge :tail)
            (vmulpd (y 1) (y 0) (m r9 rax 8))
            (vmovupd (y 2) (m rdi rax 8))
            (vaddpd (y 2) (y 2) (y 1))
            (vmovupd (m rdi rax 8) (y 2))
            (add rax 4) (jmp :vec)
            :tail
            (cmp rax (m r8 nil 1 8)) (jge :tend)
            (vmovsd (x 1) (m r9 rax 8))
            (vmulsd (x 1) (x 0) (x 1))
            (vmovsd (x 2) (m rdi rax 8))
            (vaddsd (x 2) (x 2) (x 1))
            (vmovsd (m rdi rax 8) (x 2))
            (add rax 1) (jmp :tail)
            :tend
            (add r9 (m r8 nil 1 24))
            (add r10 1) (jmp :p)
            :pend
            (add rsi (m r8 nil 1 32))
            (add rdi (m r8 nil 1 24))
            (sub rcx 1) (jg :row)
            :done
            (vzeroupper) (xor32 rax rax) (ret))))

;;;; Memory

(defconst nl-ndarray-packed--page 4096)

(defun nl-ndarray-packed--map (bytes)
  "Map BYTES of fresh zeroed read-write memory."
  (let ((p (syscall-direct 9 0 bytes 3 34 -1 0)))
    (if (< p 0) (nl-ndarray--error "mmap of %d bytes failed: %d" bytes p) p)))

(defun nl-ndarray-packed--load (bytes)
  "Put the machine code BYTES on read-execute pages and return its address."
  (let* ((size (* nl-ndarray-packed--page
                  (/ (+ (length bytes) nl-ndarray-packed--page -1)
                     nl-ndarray-packed--page)))
         (p (nl-ndarray-packed--map size))
         (r 0))
    (ptr-write-bytes p (apply #'unibyte-string bytes))
    (setq r (syscall-direct 10 p size 5 0 0 0))
    (if (< r 0) (nl-ndarray--error "mprotect failed: %d" r) p)))

(defvar nl-ndarray-packed--code nil
  "Alist of kernel name and address, filled on first use.")

(defun nl-ndarray-packed--kernel (name)
  (or (cdr (assq name nl-ndarray-packed--code))
      (let ((p (nl-ndarray-packed--load
                (nl-ndarray-packed--assemble
                 (cdr (assq name nl-ndarray-packed--kernels))))))
        (push (cons name p) nl-ndarray-packed--code)
        p)))

(defvar nl-ndarray-packed--table nil
  "One page of 512 eight-byte slots that pass arguments to the kernels.")

(defun nl-ndarray-packed--table ()
  (or nl-ndarray-packed--table
      (setq nl-ndarray-packed--table
            (nl-ndarray-packed--map nl-ndarray-packed--page))))

(defsubst nl-ndarray-packed--peek (addr i)
  (ptr-call-typed (nl-ndarray-packed--kernel 'get) 16 addr i 0 0 0 0))

(defsubst nl-ndarray-packed--poke (addr i value)
  (ptr-call-typed (nl-ndarray-packed--kernel 'set) 1 value addr i 0 0 0))

(defvar nl-ndarray-packed--available 'unknown)

;;;###autoload
(defun nl-ndarray-packed-available-p ()
  "Return non-nil when machine code can be used on this system."
  (when (eq nl-ndarray-packed--available 'unknown)
    (setq nl-ndarray-packed--available
          (and (eq system-type 'gnu/linux)
               (string-match-p "\\`x86_64" system-configuration)
               (fboundp 'syscall-direct)
               (fboundp 'ptr-call)
               (fboundp 'ptr-call-typed)
               (fboundp 'ptr-read-bytes)
               (fboundp 'ptr-read-u64)
               (fboundp 'ptr-write-bytes)
               (fboundp 'ptr-write-u64)
               ;; Linux lists avx2 only when it also saves the AVX state.
               (with-temp-buffer
                 (condition-case nil
                     (progn (insert-file-contents "/proc/cpuinfo")
                            (goto-char (point-min))
                            (and (re-search-forward "^flags.*[ \t]avx2\\( \\|$\\)"
                                                    nil t)
                                 t))
                   (error nil))))))
  nl-ndarray-packed--available)

;;;; Objects

(defun nl-ndarray-packed--check (a)
  (unless (nl-ndarray-packed-p a)
    (nl-ndarray--error "not a packed array: %S" a))
  (when (nl-ndarray-packed-freed a)
    (nl-ndarray--error "the packed array has been freed"))
  a)

(defun nl-ndarray-packed--round (n)
  (* 4 (/ (+ n 3) 4)))

(defun nl-ndarray-packed--alloc (n)
  "Return a new array of N zeros, native when possible."
  (unless (and (integerp n) (>= n 0))
    (nl-ndarray--error "bad length: %S" n))
  (if (and (not nl-ndarray-packed-force-lisp) (nl-ndarray-packed-available-p))
      (let* ((cap (nl-ndarray-packed--round n))
             (bytes (* nl-ndarray-packed--page
                       (max 1 (/ (+ (* 8 cap) nl-ndarray-packed--page -1)
                                 nl-ndarray-packed--page)))))
        (nl-ndarray-packed--make :addr (nl-ndarray-packed--map bytes)
                                 :len n :cap cap :bytes bytes))
    (nl-ndarray-packed--make :len n :cap n :vec (make-vector n 0.0))))

(defun nl-ndarray-packed--get (a i)
  (if (nl-ndarray-packed-vec a)
      (aref (nl-ndarray-packed-vec a) i)
    (nl-ndarray-packed--peek (nl-ndarray-packed-addr a) i)))

(defun nl-ndarray-packed--put (a i value)
  (if (nl-ndarray-packed-vec a)
      (aset (nl-ndarray-packed-vec a) i value)
    (nl-ndarray-packed--poke (nl-ndarray-packed-addr a) i value)))

(defun nl-ndarray-packed--pad (a)
  "Restore the zeros after the last element of the native array A."
  (let ((i (nl-ndarray-packed-len a)))
    (while (< i (nl-ndarray-packed-cap a))
      (nl-ndarray-packed--poke (nl-ndarray-packed-addr a) i 0.0)
      (setq i (1+ i)))))

(defun nl-ndarray-packed-free (a)
  "Release the memory of A.  Using A afterwards is an error."
  (nl-ndarray-packed--check a)
  (when (nl-ndarray-packed-addr a)
    (syscall-direct 11 (nl-ndarray-packed-addr a) (nl-ndarray-packed-bytes a)
                    0 0 0 0))
  (setf (nl-ndarray-packed-freed a) t
        (nl-ndarray-packed-addr a) nil
        (nl-ndarray-packed-vec a) nil)
  nil)

(defsubst nl-ndarray-packed--float (x)
  (cond ((floatp x) x)
        ((integerp x) (float x))
        (t (nl-ndarray--error "not a number: %S" x))))

(defun nl-ndarray-packed-length (a)
  "Return the number of elements of A."
  (nl-ndarray-packed-len (nl-ndarray-packed--check a)))

(defun nl-ndarray-packed--index (a i)
  (let ((n (nl-ndarray-packed-length a)))
    (unless (and (integerp i) (>= i (- n)) (< i n))
      (nl-ndarray--error "index %S out of bounds for length %d" i n))
    (if (< i 0) (+ i n) i)))

(defun nl-ndarray-packed-ref (a i)
  "Return element I of A; a negative I counts from the end."
  (let ((i (nl-ndarray-packed--index a i)))
    (nl-ndarray-packed--get a i)))

(defun nl-ndarray-packed-set (a i value)
  "Set element I of A to the number VALUE and return VALUE as a float."
  (let ((i (nl-ndarray-packed--index a i))
        (value (nl-ndarray-packed--float value)))
    (nl-ndarray-packed--put a i value)
    value))

;;;; Lisp vectors

;; Values cross in blocks.  The buffers of one block (the integers, then the
;; bytes) share one mapping, made on first use.  A conversion takes it and
;; puts it back when done; a nested one (from a timer, say) finds it taken and
;; maps its own, which is released afterwards.
(defconst nl-ndarray-packed--block 4096)
(defconst nl-ndarray-packed--scratch-bytes
  (* 9 nl-ndarray-packed--block))

(defvar nl-ndarray-packed--scratch nil
  "Address of the idle block buffers, or nil.")

(defvar nl-ndarray-packed--powers nil
  "Vector of the powers of two that the bytes of `split' stand for.")

(defun nl-ndarray-packed--powers ()
  (or nl-ndarray-packed--powers
      (let ((v (make-vector (1+ nl-ndarray-packed--other) 0.0)))
        (dotimes (i nl-ndarray-packed--other)
          (aset v i (ldexp 1.0 (- (+ i nl-ndarray-packed--min-exponent)
                                  nl-ndarray-packed--exponent-offset))))
        (setq nl-ndarray-packed--powers v))))

(defun nl-ndarray-packed--read (a out start)
  "Store the elements of the native array A in the vector OUT from START."
  (let ((n (nl-ndarray-packed-len a))
        (from (nl-ndarray-packed-addr a))
        (code (nl-ndarray-packed--kernel 'split))
        (powers (nl-ndarray-packed--powers))
        (two53 nl-ndarray-packed--2^53)
        (other nl-ndarray-packed--other)
        (ints nil)
        (at 0))
    (unwind-protect
        (progn
          (setq ints (prog1 nl-ndarray-packed--scratch
                       (setq nl-ndarray-packed--scratch nil)))
          (unless ints
            (setq ints (nl-ndarray-packed--map
                        nl-ndarray-packed--scratch-bytes)))
          (while (< at n)
            (let* ((m (min nl-ndarray-packed--block (- n at)))
                   (bytes (+ ints (* 8 nl-ndarray-packed--block)))
                   (s (progn (ptr-call code (+ from (* 8 at)) ints bytes m 0 0)
                             (ptr-read-bytes bytes m)))
                   (to (+ start at))
                   (i 0))
              (while (< i m)
                (let ((e (aref s i)))
                  (aset out (+ to i)
                        (if (= e other)
                            (nl-ndarray-packed--peek from (+ at i))
                          (* (- (ptr-read-u64 ints (* 8 i)) two53)
                             (aref powers e)))))
                (setq i (1+ i)))
              (setq at (+ at m)))))
      (when ints
        (if nl-ndarray-packed--scratch
            (syscall-direct 11 ints nl-ndarray-packed--scratch-bytes 0 0 0 0)
          (setq nl-ndarray-packed--scratch ints))))))

(defun nl-ndarray-packed--fill-from (a vector start)
  "Fill A with the numbers of VECTOR from START, which holds enough of them."
  (let ((n (nl-ndarray-packed-len a))
        (v (nl-ndarray-packed-vec a))
        (i 0))
    (if v
        (while (< i n)
          (aset v i (nl-ndarray-packed--float (aref vector (+ start i))))
          (setq i (1+ i)))
      ;; Four floats travel in one call.
      (let ((to (nl-ndarray-packed-addr a))
            (code (nl-ndarray-packed--kernel 'put4))
            (end (- n 3)))
        (while (< i end)
          (let ((k (+ start i)))
            (ptr-call-typed
             code 15
             (nl-ndarray-packed--float (aref vector k))
             (nl-ndarray-packed--float (aref vector (+ k 1)))
             (nl-ndarray-packed--float (aref vector (+ k 2)))
             (nl-ndarray-packed--float (aref vector (+ k 3)))
             to i))
          (setq i (+ i 4)))
        (while (< i n)
          (nl-ndarray-packed--poke
           to i (nl-ndarray-packed--float (aref vector (+ start i))))
          (setq i (1+ i)))))))

(defun nl-ndarray-packed--check-range (vector start count)
  "Signal unless VECTOR has COUNT elements from START."
  (unless (vectorp vector)
    (nl-ndarray--error "not a vector: %S" vector))
  (unless (and (integerp start) (>= start 0)
               (<= start (- (length vector) count)))
    (nl-ndarray--error "%d elements from %S do not fit a vector of length %d"
                       count start (length vector))))

(defun nl-ndarray-packed-from-vector (vector)
  "Return a packed array of the numbers in VECTOR."
  (unless (vectorp vector)
    (nl-ndarray--error "not a vector: %S" vector))
  (let ((a (nl-ndarray-packed--alloc (length vector)))
        (done nil))
    (unwind-protect
        (progn (nl-ndarray-packed--fill-from a vector 0)
               (setq done t))
      (unless done (nl-ndarray-packed-free a)))
    a))

(defun nl-ndarray-packed-copy-from-vector (a vector &optional start)
  "Fill A with the numbers in VECTOR from index START (default 0); return A.
VECTOR must hold as many elements from START as A has.  When an element
is not a number, A may already be partly overwritten."
  (let ((start (or start 0)))
    (nl-ndarray-packed--check-range vector start (nl-ndarray-packed-length a))
    (nl-ndarray-packed--fill-from a vector start)
    a))

(defun nl-ndarray-packed-copy-to-vector (a vector &optional start)
  "Write the elements of A into VECTOR from index START (default 0).
VECTOR must have room for all of them.  Return VECTOR."
  (let ((start (or start 0))
        (n (nl-ndarray-packed-length a))
        (v (nl-ndarray-packed-vec a))
        (i 0))
    (nl-ndarray-packed--check-range vector start n)
    (cond (v (while (< i n)
               (aset vector (+ start i) (aref v i))
               (setq i (1+ i))))
          ((> n 0) (nl-ndarray-packed--read a vector start)))
    vector))

(defun nl-ndarray-packed-to-vector (a)
  "Return the elements of A as a new vector."
  (nl-ndarray-packed-copy-to-vector
   a (make-vector (nl-ndarray-packed-length a) 0.0)))

;;;; Bytes

(defun nl-ndarray-packed--encode-double (x)
  "Return the eight little-endian bytes of the double X."
  (let ((neg (< (copysign 1.0 x) 0))
        hi lo)
    (cond
     ((isnan x)
      (let* ((text (format "%S" x))
             (payload (if (string-match "\\([0-9]+\\)\\.0e\\+NaN" text)
                          (string-to-number (match-string 1 text))
                        0)))
        (setq hi (logior #x7ff80000 (ash payload -32))
              lo (logand payload #xffffffff))))
     ((= x 0) (setq hi 0 lo 0))
     ((= (abs x) 1.0e+INF) (setq hi #x7ff00000 lo 0))
     (t
      (let* ((f (frexp (abs x)))
             (e (+ (cdr f) 1022))
             (mant (if (> e 0)
                       (- (truncate (ldexp (car f) 53)) (ash 1 52))
                     (truncate (ldexp (car f) (+ (cdr f) 1074))))))
        (setq hi (logior (ash (max e 0) 20) (ash mant -32))
              lo (logand mant #xffffffff)))))
    (when neg (setq hi (logior hi #x80000000)))
    (append (nl-ndarray-packed--le lo 4) (nl-ndarray-packed--le hi 4))))

(defun nl-ndarray-packed--decode-double (s start)
  "Return the double whose eight little-endian bytes are at START in S."
  (let* ((word (lambda (k) (logior (aref s k) (ash (aref s (+ k 1)) 8)
                                   (ash (aref s (+ k 2)) 16)
                                   (ash (aref s (+ k 3)) 24))))
         (lo (funcall word start))
         (hi (funcall word (+ start 4)))
         (neg (/= 0 (logand hi #x80000000)))
         (e (logand (ash hi -20) #x7ff))
         (mant (+ (ash (logand hi #xfffff) 32) lo))
         (x (cond ((= e #x7ff)
                   (if (= mant 0)
                       1.0e+INF
                     (read (format "%d.0e+NaN" (logand mant (1- (ash 1 51)))))))
                  ((= e 0) (ldexp (float mant) -1074))
                  (t (ldexp (float (+ mant (ash 1 52))) (- e 1075))))))
    (if neg (- x) x)))

(defun nl-ndarray-packed-from-bytes (string)
  "Return a packed array from the little-endian doubles in the unibyte STRING."
  (unless (and (stringp string) (not (multibyte-string-p string))
               (= 0 (% (length string) 8)))
    (nl-ndarray--error "not a unibyte string of doubles"))
  (let* ((n (/ (length string) 8))
         (a (nl-ndarray-packed--alloc n)))
    (cond ((nl-ndarray-packed-vec a)
           (dotimes (i n)
             (aset (nl-ndarray-packed-vec a) i
                   (nl-ndarray-packed--decode-double string (* 8 i)))))
          ((> n 0) (ptr-write-bytes (nl-ndarray-packed-addr a) string)))
    a))

(defun nl-ndarray-packed-to-bytes (a)
  "Return the elements of A as a unibyte string of little-endian doubles."
  (let ((n (nl-ndarray-packed-length a)))
    (cond ((= n 0) (unibyte-string))
          ((nl-ndarray-packed-vec a)
           (apply #'concat
                  (mapcar (lambda (x)
                            (apply #'unibyte-string
                                   (nl-ndarray-packed--encode-double x)))
                          (nl-ndarray-packed-vec a))))
          (t (ptr-read-bytes (nl-ndarray-packed-addr a) (* 8 n))))))

;;;; Expressions

;; A plan holds an expression: its parameters, the parsed tree, the constants,
;; the Lisp function of one element and the machine code made for each
;; combination of array and number arguments.
(cl-defstruct (nl-ndarray-packed--plan (:constructor nl-ndarray-packed--plan-make)
                                       (:copier nil))
  params tree consts function codes)

(defvar nl-ndarray-packed--plans (make-hash-table :test 'equal))

(defconst nl-ndarray-packed--registers 16)

(defun nl-ndarray-packed--parse (expr params consts)
  "Parse EXPR.  CONSTS is a cell whose car collects the constants.
Return (TREE . LISP-FORM)."
  (cond
   ((numberp expr)
    (let ((x (float expr)))
      (cons (list 'const (nl-ndarray-packed--constant x consts)) x)))
   ((and (symbolp expr) (memq expr params))
    (cons (list 'param (- (length params) (length (memq expr params)))) expr))
   ((and (consp expr) (memq (car expr) '(+ - * / sqrt abs min max))
         (proper-list-p expr) (cdr expr))
    (let* ((op (car expr))
           (args (mapcar (lambda (e) (nl-ndarray-packed--parse e params consts))
                         (cdr expr)))
           (n (length args)))
      (cond
       ((memq op '(sqrt abs))
        (unless (= n 1) (nl-ndarray--error "%S takes one argument: %S" op expr))
        (when (eq op 'abs) (nl-ndarray-packed--constant -0.0 consts))
        (cons (list op (car (car args))) (list op (cdr (car args)))))
       ((= n 1)
        (cond ((eq op '-)
               (nl-ndarray-packed--constant -0.0 consts)
               (cons (list 'neg (car (car args))) (list '- (cdr (car args)))))
              ((eq op '/)
               (cons (list '/ (list 'const (nl-ndarray-packed--constant 1.0 consts))
                           (car (car args)))
                     (list '/ 1.0 (cdr (car args)))))
              (t (car args))))
       (t (let ((tree (car (car args)))
                (rest (mapcar #'car (cdr args))))
            ;; As in Lisp, (min A B C...) returns the first NaN of B C...:
            ;; fold those with `first-min' and join A last.
            (if (and (memq op '(min max)) (cdr rest))
                (let ((tail (car rest)))
                  (dolist (next (cdr rest))
                    (setq tail (list (if (eq op 'min) 'first-min 'first-max)
                                     tail next)))
                  (setq tree (list op tree tail)))
              (dolist (next rest)
                (setq tree (list op tree next))))
            (cons tree (cons op (mapcar #'cdr args))))))))
   (t (nl-ndarray--error "cannot compile: %S" expr))))

(defun nl-ndarray-packed--constant (x consts)
  "Return the index of the constant X in (car CONSTS), adding it if new."
  (let ((tail (cl-member x (car consts) :test #'eql)))
    (if tail
        (- (length (car consts)) (length tail))
      (setcar consts (append (car consts) (list x)))
      (1- (length (car consts))))))

(defun nl-ndarray-packed--need (tree d)
  "Return the highest register used to compute TREE into register D."
  (cond ((memq (car tree) '(param const)) d)
        ((eq (car tree) 'sqrt) (nl-ndarray-packed--need (nth 1 tree) d))
        ((eq (car tree) 'neg)
         (max (+ d 1) (nl-ndarray-packed--need (nth 1 tree) d)))
        ((eq (car tree) 'abs)
         (max (+ d 2) (nl-ndarray-packed--need (nth 1 tree) d)))
        (t (max (cond ((memq (car tree) '(first-min first-max)) (+ d 3))
                      ((memq (car tree) '(min max)) (+ d 2))
                      (t (+ d 1)))
                (nl-ndarray-packed--need (nth 1 tree) d)
                (nl-ndarray-packed--need (nth 2 tree) (1+ d))))))

(defun nl-ndarray-packed--plan (params expr)
  (let ((key (cons params expr)))
    (or (gethash key nl-ndarray-packed--plans)
        (progn
          (unless (and (proper-list-p params)
                       (cl-every (lambda (s) (and (symbolp s) s (not (eq s t))))
                                 params))
            (nl-ndarray--error "bad parameter list: %S" params))
          (let* ((consts (list nil))
                 (parsed (nl-ndarray-packed--parse expr params consts)))
            (when (>= (nl-ndarray-packed--need (car parsed) 0)
                      nl-ndarray-packed--registers)
              (nl-ndarray--error "expression needs more than %d registers"
                                 nl-ndarray-packed--registers))
            (when (> (+ (length params) (length (car consts))) 512)
              (nl-ndarray--error "expression has too many values"))
            (puthash key
                     (nl-ndarray-packed--plan-make
                      :params params :tree (car parsed) :consts (car consts)
                      :function (eval (list 'lambda params (cdr parsed)) t))
                     nl-ndarray-packed--plans))))))

(defun nl-ndarray-packed--emit (tree d arrays nparams consts)
  "Return instructions computing TREE into register D.
ARRAYS tells for each parameter whether it is an array."
  (let* ((op (car tree))
         (y (list 'y d))
         (slot (lambda (k) (list 'm 'rdx nil 1 (* 8 k))))
         (konst (lambda (x) (+ nparams (- (length consts)
                                          (length (cl-member x consts
                                                             :test #'eql))))))
         (sub (lambda (node reg)
                (nl-ndarray-packed--emit node reg arrays nparams consts))))
    (cond
     ((eq op 'const)
      (list (list 'vbroadcastsd y (funcall slot (+ nparams (nth 1 tree))))))
     ((eq op 'param)
      (if (nth (nth 1 tree) arrays)
          (list (list 'mov 'r8 (funcall slot (nth 1 tree)))
                (list 'vmovupd y '(m r8 rax)))
        (list (list 'vbroadcastsd y (funcall slot (nth 1 tree))))))
     ((eq op 'sqrt)
      (append (funcall sub (nth 1 tree) d) (list (list 'vsqrtpd y y))))
     ((eq op 'neg)
      (let ((s (list 'y (+ d 1))))
        (append (funcall sub (nth 1 tree) d)
                (list (list 'vbroadcastsd s (funcall slot (funcall konst -0.0)))
                      (list 'vxorpd y y s)))))
     ;; NeLisp's `abs' returns a NaN unchanged.
     ((eq op 'abs)
      (let ((mask (list 'y (+ d 1)))
            (s (list 'y (+ d 2))))
        (append (funcall sub (nth 1 tree) d)
                (list (list 'vcmppd mask y y 3)
                      (list 'vbroadcastsd s (funcall slot (funcall konst -0.0)))
                      (list 'vandnpd s s y)
                      (list 'vblendvpd y s y mask)))))
     (t
      (let ((z (list 'y (+ d 1)))
            (mask (list 'y (+ d 2))))
        (append
         (funcall sub (nth 1 tree) d)
         (funcall sub (nth 2 tree) (1+ d))
         (cond
          ((memq op '(min max))
           ;; (min x z) is z when z is NaN, else x unless z is smaller.
           (list (list (if (eq op 'min) 'vminpd 'vmaxpd) y z y)
                 (list 'vcmppd mask z z 3)
                 (list 'vblendvpd y y z mask)))
          ;; Likewise, but a NaN already in x stays.
          ((memq op '(first-min first-max))
           (let ((nan-x (list 'y (+ d 3))))
             (list (list 'vcmppd mask z z 3)
                   (list 'vcmppd nan-x y y 3)
                   (list 'vandnpd mask nan-x mask)
                   (list (if (eq op 'first-min) 'vminpd 'vmaxpd) y z y)
                   (list 'vblendvpd y y z mask))))
          (t
           (list (list (cdr (assq op '((+ . vaddpd) (- . vsubpd) (* . vmulpd)
                                       (/ . vdivpd))))
                       y y z))))))))))

(defun nl-ndarray-packed--program (plan arrays)
  "Return the program of PLAN for ARRAYS.
The code takes rdi = destination, rsi = bytes, rdx = argument table."
  (append
   '((xor32 rax rax) (cmp rax rsi) (jge :end) :top)
   (nl-ndarray-packed--emit (nl-ndarray-packed--plan-tree plan) 0 arrays
                            (length (nl-ndarray-packed--plan-params plan))
                            (nl-ndarray-packed--plan-consts plan))
   '((vmovupd (m rdi rax) (y 0))
     (add rax 32) (cmp rax rsi) (jl :top)
     :end
     (vzeroupper) (xor32 rax rax) (ret))))

(defun nl-ndarray-packed--native-run (plan dest args)
  (let* ((arrays (mapcar #'nl-ndarray-packed-p args))
         (code (cdr (assoc arrays (nl-ndarray-packed--plan-codes plan))))
         (table (nl-ndarray-packed--table))
         (k 0))
    (unless code
      (setq code (nl-ndarray-packed--load
                  (nl-ndarray-packed--assemble
                   (nl-ndarray-packed--program plan arrays))))
      (push (cons arrays code) (nl-ndarray-packed--plan-codes plan)))
    (dolist (a args)
      (if (nl-ndarray-packed-p a)
          (ptr-write-u64 table (* 8 k) (nl-ndarray-packed-addr a))
        (nl-ndarray-packed--poke table k a))
      (setq k (1+ k)))
    (dolist (c (nl-ndarray-packed--plan-consts plan))
      (nl-ndarray-packed--poke table k c)
      (setq k (1+ k)))
    (ptr-call code (nl-ndarray-packed-addr dest)
              (* 8 (nl-ndarray-packed--round (nl-ndarray-packed-len dest)))
              table 0 0 0)
    (nl-ndarray-packed--pad dest)))

(defun nl-ndarray-packed--run (plan args &optional dest)
  "Evaluate PLAN on ARGS into DEST, or into a new array."
  (unless (= (length args) (length (nl-ndarray-packed--plan-params plan)))
    (nl-ndarray--error "wanted %d arguments, got %d"
                       (length (nl-ndarray-packed--plan-params plan))
                       (length args)))
  (let (n (native t))
    (setq args (mapcar (lambda (a)
                         (if (nl-ndarray-packed-p a)
                             (progn
                               (nl-ndarray-packed--check a)
                               (cond ((null n) (setq n (nl-ndarray-packed-len a)))
                                     ((/= n (nl-ndarray-packed-len a))
                                      (nl-ndarray--error
                                       "lengths differ: %d and %d"
                                       n (nl-ndarray-packed-len a))))
                               (when (nl-ndarray-packed-vec a) (setq native nil))
                               a)
                           (nl-ndarray-packed--float a)))
                       args))
    (cond (dest
           (nl-ndarray-packed--check dest)
           (cond ((null n) (setq n (nl-ndarray-packed-len dest)))
                 ((/= n (nl-ndarray-packed-len dest))
                  (nl-ndarray--error "lengths differ: %d and %d"
                                     n (nl-ndarray-packed-len dest)))))
          ((null n) (nl-ndarray--error "no array among the arguments"))
          (t (setq dest (nl-ndarray-packed--alloc n))))
    (if (and native (not (nl-ndarray-packed-vec dest)))
        (nl-ndarray-packed--native-run plan dest args)
      (let ((f (nl-ndarray-packed--plan-function plan)))
        (dotimes (i n)
          (nl-ndarray-packed--put
           dest i (apply f (mapcar (lambda (a)
                                     (if (nl-ndarray-packed-p a)
                                         (nl-ndarray-packed--get a i)
                                       a))
                                   args))))))
    dest))

;;;###autoload
(defun nl-ndarray-packed-compile (params expr)
  "Return a function of PARAMS that computes EXPR for every element at once.
EXPR uses + - * / sqrt abs min max, numbers and the symbols in PARAMS.
Each argument of the function is a packed array or a number, at least one
is an array, and the result is a new array.  One more argument, an array
(which may be an input), receives the result instead.  Numbers are
doubles, so constant integer division is not truncated."
  (let ((plan (nl-ndarray-packed--plan params expr))
        (count (length params)))
    (lambda (&rest args)
      (if (= (length args) (1+ count))
          (nl-ndarray-packed--run
           plan (butlast args)
           (nl-ndarray-packed--check (car (last args))))
        (nl-ndarray-packed--run plan args)))))

;;;; Elementwise functions

(defun nl-ndarray-packed--binary (op a b dest)
  (nl-ndarray-packed--run (nl-ndarray-packed--plan '(x y) (list op 'x 'y))
                          (list a b) dest))

(defun nl-ndarray-packed-add (a b &optional dest)
  "Return A + B in DEST or a new array; one of A and B may be a number."
  (nl-ndarray-packed--binary '+ a b dest))

(defun nl-ndarray-packed-sub (a b &optional dest)
  "Return A - B in DEST or a new array; one of A and B may be a number."
  (nl-ndarray-packed--binary '- a b dest))

(defun nl-ndarray-packed-mul (a b &optional dest)
  "Return A * B in DEST or a new array; one of A and B may be a number."
  (nl-ndarray-packed--binary '* a b dest))

(defun nl-ndarray-packed-div (a b &optional dest)
  "Return A / B in DEST or a new array; one of A and B may be a number."
  (nl-ndarray-packed--binary '/ a b dest))

(defun nl-ndarray-packed--unary (expr a dest)
  (nl-ndarray-packed--check a)
  (nl-ndarray-packed--run (nl-ndarray-packed--plan '(x) expr) (list a) dest))

(defun nl-ndarray-packed-sqrt (a &optional dest)
  "Return the square roots of A in DEST or a new array."
  (nl-ndarray-packed--unary '(sqrt x) a dest))

(defun nl-ndarray-packed-abs (a &optional dest)
  "Return the absolute values of A in DEST or a new array."
  (nl-ndarray-packed--unary '(abs x) a dest))

(defun nl-ndarray-packed-negative (a &optional dest)
  "Return the negation of A in DEST or a new array."
  (nl-ndarray-packed--unary '(- x) a dest))

(defun nl-ndarray-packed-copy (a)
  "Return a copy of A."
  (nl-ndarray-packed--unary 'x a nil))

(defun nl-ndarray-packed-fill (a value)
  "Set every element of A to the number VALUE and return A."
  (nl-ndarray-packed--run (nl-ndarray-packed--plan '(x) 'x)
                          (list (nl-ndarray-packed--float value))
                          (nl-ndarray-packed--check a)))

(defun nl-ndarray-packed-make (n &optional value)
  "Return a new packed array of N elements equal to VALUE (default 0.0)."
  (let ((value (and value (nl-ndarray-packed--float value)))
        (a (nl-ndarray-packed--alloc n)))
    (when value (nl-ndarray-packed-fill a value))
    a))

(defun nl-ndarray-packed-range (start step n)
  "Return the N elements START + I * STEP."
  (let* ((start (nl-ndarray-packed--float start))
         (step (nl-ndarray-packed--float step))
         (a (nl-ndarray-packed--alloc n)))
    (if (nl-ndarray-packed-vec a)
        (dotimes (i n)
          (aset (nl-ndarray-packed-vec a) i (+ start (* (float i) step))))
      (let ((table (nl-ndarray-packed--table)))
        (dotimes (i 5)
          (nl-ndarray-packed--poke table i (float i)))
        (ptr-call-typed (nl-ndarray-packed--kernel 'range) 3 start step
                        (nl-ndarray-packed-addr a)
                        (* 8 (nl-ndarray-packed-cap a)) table 0)
        (nl-ndarray-packed--pad a)))
    a))

;;;; Reductions

(defun nl-ndarray-packed--lanes (n term)
  "Add TERM (a function of the index) for indices below N in four lanes."
  (let ((l (make-vector 4 0.0)))
    (dotimes (i n)
      (aset l (% i 4) (+ (aref l (% i 4)) (funcall term i))))
    (+ (+ (aref l 0) (aref l 2)) (+ (aref l 1) (aref l 3)))))

(defun nl-ndarray-packed-sum (a)
  "Return the sum of A, added in four lanes."
  (let ((n (nl-ndarray-packed-length a)))
    (if (nl-ndarray-packed-vec a)
        (nl-ndarray-packed--lanes
         n (lambda (i) (aref (nl-ndarray-packed-vec a) i)))
      (ptr-call-typed (nl-ndarray-packed--kernel 'sum) 16
                      (nl-ndarray-packed-addr a)
                      (* 8 (nl-ndarray-packed--round n)) 0 0 0 0))))

(defun nl-ndarray-packed-dot (a b)
  "Return the dot product of A and B, added in four lanes."
  (let ((n (nl-ndarray-packed-length a))
        (m (nl-ndarray-packed-length b)))
    (unless (= n m) (nl-ndarray--error "lengths differ: %d and %d" n m))
    (if (or (nl-ndarray-packed-vec a) (nl-ndarray-packed-vec b))
        (nl-ndarray-packed--lanes
         n (lambda (i) (* (nl-ndarray-packed--get a i)
                          (nl-ndarray-packed--get b i))))
      (ptr-call-typed (nl-ndarray-packed--kernel 'dot) 16
                      (nl-ndarray-packed-addr a) (nl-ndarray-packed-addr b)
                      (* 8 (nl-ndarray-packed--round n)) 0 0 0))))

(defun nl-ndarray-packed--extreme2 (acc y maxp)
  "Return the smaller of ACC and Y, or the larger when MAXP.  NaN sticks."
  (cond ((isnan acc) acc)
        ((isnan y) y)
        ((< y acc) (if maxp acc y))
        ((< acc y) (if maxp y acc))
        ((eq (< (copysign 1.0 y) 0) maxp) acc)
        (t y)))

(defun nl-ndarray-packed--extreme (a maxp)
  (let* ((n (nl-ndarray-packed-length a))
         (acc (if maxp -1.0e+INF 1.0e+INF))
         (i 0))
    (when (= n 0)
      (nl-ndarray--error "%s of an empty array" (if maxp "max" "min")))
    ;; The kernel takes whole vectors only, so that padding is not seen.
    (unless (nl-ndarray-packed-vec a)
      (setq i (* 4 (/ n 4))
            acc (ptr-call-typed
                 (nl-ndarray-packed--kernel (if maxp 'max 'min)) 17
                 acc (nl-ndarray-packed-addr a) (* 8 i) 0 0 0)))
    (while (< i n)
      (setq acc (nl-ndarray-packed--extreme2 acc (nl-ndarray-packed--get a i) maxp)
            i (1+ i)))
    (if (isnan acc) 0.0e+NaN acc)))

(defun nl-ndarray-packed-min (a)
  "Return the smallest element of A."
  (nl-ndarray-packed--extreme a nil))

(defun nl-ndarray-packed-max (a)
  "Return the largest element of A."
  (nl-ndarray-packed--extreme a t))

;;;; Matrix product

(defun nl-ndarray-packed-matmul (a b m k n)
  "Return the M x N product of the M x K matrix A and the K x N matrix B.
Matrices are row-major; element (I, J) is accumulated for P from 0 to K-1."
  (dolist (d (list m k n))
    (unless (and (integerp d) (>= d 0))
      (nl-ndarray--error "bad dimension: %S" d)))
  (unless (= (nl-ndarray-packed-length a) (* m k))
    (nl-ndarray--error "lengths differ: %d and %d" (nl-ndarray-packed-length a)
                       (* m k)))
  (unless (= (nl-ndarray-packed-length b) (* k n))
    (nl-ndarray--error "lengths differ: %d and %d" (nl-ndarray-packed-length b)
                       (* k n)))
  (let ((c (nl-ndarray-packed--alloc (* m n))))
    (if (or (nl-ndarray-packed-vec a) (nl-ndarray-packed-vec b)
            (nl-ndarray-packed-vec c))
        (dotimes (i m)
          (dotimes (j n)
            (let ((s 0.0))
              (dotimes (p k)
                (setq s (+ s (* (nl-ndarray-packed--get a (+ (* i k) p))
                                (nl-ndarray-packed--get b (+ (* p n) j))))))
              (nl-ndarray-packed--put c (+ (* i n) j) s))))
      (let ((table (nl-ndarray-packed--table))
            (slot 0))
        (dolist (v (list k n (* 4 (/ n 4)) (* 8 n) (* 8 k)))
          (ptr-write-u64 table slot v)
          (setq slot (+ slot 8)))
        (ptr-call (nl-ndarray-packed--kernel 'matmul)
                  (nl-ndarray-packed-addr c) (nl-ndarray-packed-addr a)
                  (nl-ndarray-packed-addr b) m table 0)))
    c))

(provide 'nl-ndarray-packed)
;;; nl-ndarray-packed.el ends here
