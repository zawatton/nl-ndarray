#!/usr/bin/env python3
"""Compare the assembler of nl-ndarray-packed with GNU as.

Every instruction of the kernels, of fused expressions that reach all sixteen
vector registers, and of a set of extra operand shapes is printed by the Lisp
assembler with its bytes, assembled again by `as', and compared.

Usage: ndarray-packed-asm-check.py --lisp /path/to/nelisp-or-emacs [--tamper]
--tamper flips one bit of one byte and must make the check fail.
"""

import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DUMP = r"""
(require 'nl-ndarray-packed)

(defun ck-operand (v size)
  (cond ((symbolp v) (symbol-name v))
        ((integerp v) (number-to-string v))
        ((eq (car v) 'y) (format "ymm%d" (nth 1 v)))
        ((eq (car v) 'x) (format "xmm%d" (nth 1 v)))
        (t (format "%s ptr [%s%s%s]" size (nth 1 v)
                   (if (nth 2 v) (format "+%s*%d" (nth 2 v) (or (nth 3 v) 1)) "")
                   (if (nth 4 v) (format "+%d" (nth 4 v)) "")))))

(defun ck-text (ins len)
  (let* ((op (car ins))
         (size (cond ((memq op '(vmovsd vbroadcastsd vaddsd vmulsd mov add sub cmp imul div))
                      "qword")
                     ((eq op 'mov32) "dword")
                     ((eq (car-safe (nth 1 ins)) 'x) "xmmword")
                     (t "ymmword"))))
    (cond
     ((assq op nl-ndarray-packed--jumps)
      (format "{disp32} %s . + (%d)" op (+ len (nth 1 ins))))
     ((eq op 'mov8)
      (let ((src (nth 2 ins)))
        (format "mov %s, %s" (ck-operand (nth 1 ins) "byte")
                (cond ((integerp src) src)
                      ((memq src '(rax rcx rdx rbx))
                       (concat (substring (symbol-name src) 1 2) "l"))
                      (t (format "%sb" src))))))
     ((eq op 'mov32)
      (if (eq (car-safe (nth 2 ins)) 'm)
          (format "mov %s, %s" (ck-reg32 (nth 1 ins)) (ck-operand (nth 2 ins) size))
        (format "mov %s, %s" (ck-operand (nth 1 ins) size) (ck-reg32 (nth 2 ins)))))
     ((eq op 'xor32)
      (format "xor %s, %s"
              (ck-reg32 (nth 1 ins)) (ck-reg32 (nth 2 ins))))
     (t (concat (symbol-name op) " "
                (mapconcat (lambda (v) (ck-operand v size)) (cdr ins) ", "))))))

(defun ck-reg32 (r)
  (let ((n (cdr (assq r nl-ndarray-packed--regs))))
    (if (>= n 8) (format "r%dd" n) (concat "e" (substring (symbol-name r) 1)))))

(defun ck-print (program)
  (dolist (item (nl-ndarray-packed--layout program))
    (princ (format "%s|%s\n" (ck-text (car item) (length (cdr item)))
                   (mapconcat (lambda (b) (format "%02x" b)) (cdr item) "")))))

(dolist (k nl-ndarray-packed--kernels) (ck-print (cdr k)))

;; Right-nested expressions use ever higher registers.
(dolist (expr (list (let ((e '(min (abs x) (max (- y) (sqrt k)))))
                      (dotimes (_ 12) (setq e (list '+ '(* x y) e)))
                      e)
                    (let ((e '(abs x)))
                      (dotimes (i 13)
                        (setq e (list (nth (% i 6) '(- / min max * +)) 'y e)))
                      e)
                    '(/ (+ (- x) k 2.5) (* y 255.0))
                    '(min x (max y k x) y (abs k))))
  (dolist (arrays '((t t nil) (nil t t)))
    (ck-print (nl-ndarray-packed--program
               (nl-ndarray-packed--plan '(x y k) expr) arrays))))

;; Operand shapes the kernels may come to use.
(let (forms)
  (dolist (d '(0 7 8 15))
    (dolist (s '(0 9))
      (dolist (r '(1 12))
        (dolist (op nl-ndarray-packed--arith)
          (unless (memq (car op) '(vaddsd vmulsd))
            (push (list (car op) (list 'y d) (list 'y s) (list 'y r)) forms)))
        (dolist (op '(vaddsd vmulsd))
          (push (list op (list 'x d) (list 'x s) (list 'x r)) forms))
        (push (list 'vcmppd (list 'y d) (list 'y s) (list 'y r) 3) forms)
        (push (list 'vblendvpd (list 'y d) (list 'y s) (list 'y r) (list 'y (- 15 d)))
              forms))
      (push (list 'vsqrtpd (list 'y d) (list 'y (+ s 2))) forms)
      (push (list 'vbroadcastsd (list 'y d) (list 'x s)) forms)
      (push (list 'vextractf128 (list 'x d) (list 'y s) 1) forms))
    (dolist (m '((m rdi) (m rbp) (m r13) (m r12) (m rsp) (m r8 rax)
                 (m rdi r10 8) (m r9 rax 8 24) (m rdx nil 1 127)
                 (m rdx nil 1 128) (m r11 r9 4 -200) (m rbp rax 2)))
      (push (list 'vmovupd (list 'y d) m) forms)
      (push (list 'vmovupd m (list 'y d)) forms)
      (push (list 'vmovsd (list 'x d) m) forms)
      (push (list 'vmovsd m (list 'x d)) forms)
      (push (list 'vbroadcastsd (list 'y d) m) forms)
      (push (list 'vmulpd (list 'y d) (list 'y 3) m) forms)))
  (dolist (a '(rax rcx r8 r11))
    (dolist (b '(rdx rsi r9 r10))
      (push (list 'mov a b) forms)
      (push (list 'mov a (list 'm b nil 1 16)) forms)
      (push (list 'add a b) forms)
      (push (list 'add a (list 'm b nil 1 8)) forms)
      (push (list 'cmp a b) forms)
      (push (list 'cmp a (list 'm b)) forms)
      (push (list 'test a b) forms)
      (push (list 'xor32 b b) forms))
    (dolist (k '(1 32 127 128 254 2047 853 -129))
      (dolist (op '(add sub cmp and))
        (push (list op a k) forms)))
    (dolist (k '(2 52 63))
      (push (list 'shr a k) forms))
    (push (list 'neg a) forms)
    (dolist (k (list 0 1 nl-ndarray-packed--2^52 (1- nl-ndarray-packed--2^52)
                     nl-ndarray-packed--2^53))
      (unless (< k 2) (push (list 'movabs a k) forms)))
    (dolist (b '(rdx rsi r9 r10))
      (push (list 'and a b) forms)
      (push (list 'or a b) forms)))
  (dolist (m '((m rdx) (m rbp) (m r13) (m r12 nil 1 8) (m r8 r9 2 200)))
    (dolist (src '(rax rbx r8 r10 0 255))
      (push (list 'mov8 m src) forms)))
  (dolist (a '(rax rcx rbx rbp r8 r11 r12 r13))
    (push (list 'push a) forms)
    (push (list 'pop a) forms)
    (push (list 'div a) forms)
    (dolist (k '(1 2 8 24 63))
      (push (list 'shl a k) forms)
      (push (list 'sar a k) forms)
      (push (list 'shr a k) forms))
    (dolist (b '(rdx rsi r9 r12))
      (push (list 'imul a b) forms)
      (push (list 'sub a b) forms)
      (dolist (m (list (list 'm b) (list 'm b nil 1 8) (list 'm b 'rcx 8)))
        (push (list 'imul a m) forms)
        (push (list 'sub a m) forms)
        (push (list 'mov32 a m) forms)
        (push (list 'mov32 m a) forms))))
  (push '(vzeroupper) forms)
  (push '(ret) forms)
  (ck-print (nreverse forms)))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lisp", required=True, help="nelisp or emacs binary")
    ap.add_argument("--tamper", action="store_true")
    opts = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "dump.el")
        with open(dump, "w") as f:
            f.write(DUMP)
        cmd = [opts.lisp]
        if "emacs" in os.path.basename(opts.lisp):
            cmd.append("-Q")
        cmd += ["--batch", "-L", os.path.join(ROOT, "packages/nl-ndarray/src"),
                "-l", dump]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True,
                             timeout=120).stdout
        lines = []
        seen = set()
        for line in out.splitlines():
            if "|" in line and line not in seen:
                seen.add(line)
                lines.append(line.split("|"))
        if not lines:
            sys.exit("no instructions were printed")
        if opts.tamper:
            hexes = lines[0][1]
            lines[0][1] = hexes[:-2] + "%02x" % (int(hexes[-2:], 16) ^ 1)
        src = os.path.join(tmp, "a.s")
        obj = os.path.join(tmp, "a.o")
        with open(src, "w") as f:
            f.write(".intel_syntax noprefix\n")
            for i, (text, _) in enumerate(lines):
                f.write("L%d:\n %s\n" % (i, text))
            f.write("Lend:\n")
        subprocess.run(["as", "--64", "-o", obj, src], check=True)
        binary = os.path.join(tmp, "a.bin")
        subprocess.run(["objcopy", "-O", "binary", "-j", ".text", obj, binary],
                       check=True)
        with open(binary, "rb") as f:
            code = f.read()
        symbols = {}
        for row in subprocess.run(["nm", obj], check=True, capture_output=True,
                                  text=True).stdout.splitlines():
            value, _, name = row.split()
            symbols[name] = int(value, 16)
        bad = 0
        for i, (text, mine) in enumerate(lines):
            end = symbols["L%d" % (i + 1)] if i + 1 < len(lines) else symbols["Lend"]
            theirs = code[symbols["L%d" % i]:end].hex()
            if theirs != mine:
                bad += 1
                if bad <= 10:
                    print("%-48s ours %s as %s" % (text, mine, theirs))
    print("%d distinct instructions, %d differ from GNU as" % (len(lines), bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
