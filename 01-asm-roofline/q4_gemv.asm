; =============================================================================
; q4_gemv.asm  -  Q4_0 matrix-vector multiply, AVX2 + FMA, Windows x64 ABI
;
;   void q4_gemv_avx2(const BlockQ4 *W, const float *x, float *y,
;                     int rows, int cols);
;
;   y[r] = sum_c  W[r][c] * x[c]      (cols must be a positive multiple of 32)
;
; Block layout (20 bytes, same nibble order as llama.cpp Q4_0, but fp32 scale):
;   +0   float   d        ; per-block scale
;   +4   uint8   qs[16]   ; weight j      = (qs[j] & 0x0F) - 8   j = 0..15
;                         ; weight j + 16 = (qs[j] >>   4) - 8
;
; Win64 ABI: RCX=W  RDX=x  R8=y  R9D=rows  [RSP+40 at entry]=cols
;   Only volatile GPRs are used.  XMM6-XMM8 are non-volatile -> saved in the
;   prologue and described in .pdata/.xdata so the OS can unwind through us.
; =============================================================================
default rel
section .rdata  rdata align=16
c_0F:   db 0x0F                     ; nibble mask (broadcast at run time)
c_08:   db 0x08                     ; Q4_0 zero point

section .text   code  align=16
global  q4_gemv_avx2

FRAME   equ 56                      ; 3 x 16 B XMM save area + 8 -> RSP%16 == 0

q4_gemv_avx2:
        sub     rsp, FRAME
avx2_p_alloc:
        vmovaps [rsp],      xmm6
avx2_p_x6:
        vmovaps [rsp + 16], xmm7
avx2_p_x7:
        vmovaps [rsp + 32], xmm8
avx2_p_x8:                          ; ---- end of prologue ----

        mov     r10d, [rsp + FRAME + 40]    ; cols (5th arg, on the stack)
        shr     r10d, 5                     ; nb = blocks per row
        jz      .done
        test    r9d, r9d
        jle     .done

        vpbroadcastb xmm6, [c_0F]           ; xmm6 = 16 x 0x0F
        vpbroadcastb xmm7, [c_08]           ; xmm7 = 16 x 0x08

.row:   vxorps  ymm8, ymm8, ymm8            ; row accumulator (8 lanes)
        mov     rax, rdx                    ; rax -> x[0]
        mov     r11d, r10d                  ; blocks left in this row

.blk:   ; ---- unpack 32 nibbles -> 32 signed int8 in [-8, 7] -----------------
        vmovdqu xmm0, [rcx + 4]             ; qs[0..15]
        vpsrlw  xmm1, xmm0, 4
        vpand   xmm0, xmm0, xmm6            ; low  nibbles = weights  0..15
        vpand   xmm1, xmm1, xmm6            ; high nibbles = weights 16..31
        vpsubb  xmm0, xmm0, xmm7
        vpsubb  xmm1, xmm1, xmm7

        ; ---- int8 -> int32 -> fp32 (4 vectors x 8 weights) ----------------
        vpmovsxbd ymm2, xmm0                ; w0..7
        vpsrldq   xmm0, xmm0, 8
        vpmovsxbd ymm3, xmm0                ; w8..15
        vpmovsxbd ymm4, xmm1                ; w16..23
        vpsrldq   xmm1, xmm1, 8
        vpmovsxbd ymm5, xmm1                ; w24..31
        vcvtdq2ps ymm2, ymm2
        vcvtdq2ps ymm3, ymm3
        vcvtdq2ps ymm4, ymm4
        vcvtdq2ps ymm5, ymm5

        ; ---- block dot product, then acc += d * dot ----------------------
        vmulps      ymm2, ymm2, [rax]
        vfmadd231ps ymm2, ymm3, [rax + 32]
        vfmadd231ps ymm2, ymm4, [rax + 64]
        vfmadd231ps ymm2, ymm5, [rax + 96]
        vbroadcastss ymm3, [rcx]            ; d
        vfmadd231ps ymm8, ymm2, ymm3

        add     rcx, 20                     ; next block (rows are contiguous)
        add     rax, 128                    ; next 32 floats of x
        dec     r11d
        jnz     .blk

        ; ---- horizontal sum of ymm8 -> y[r] -------------------------------
        vextractf128 xmm0, ymm8, 1
        vaddps  xmm0, xmm0, xmm8
        vmovhlps xmm1, xmm0, xmm0
        vaddps  xmm0, xmm0, xmm1
        vmovshdup xmm1, xmm0
        vaddss  xmm0, xmm0, xmm1
        vmovss  [r8], xmm0
        add     r8, 4
        dec     r9d
        jnz     .row

.done:  vzeroupper                          ; avoid AVX->SSE transition penalty
        vmovaps xmm6, [rsp]
        vmovaps xmm7, [rsp + 16]
        vmovaps xmm8, [rsp + 32]
        add     rsp, FRAME                  ; epilogue: add rsp / ret only
        ret
avx2_end:

; ---- SEH unwind data (UNWIND_INFO v1; codes listed in reverse prologue order)
%ifidn __OUTPUT_FORMAT__, win64
section .xdata  rdata align=8
avx2_xdata:
        db 1, avx2_p_x8 - q4_gemv_avx2, 7, 0           ; ver, prolog size, #codes, no FP
        db avx2_p_x8    - q4_gemv_avx2, 0x88           ; UWOP_SAVE_XMM128 xmm8
        dw 2                                           ;   at [rsp + 2*16]
        db avx2_p_x7    - q4_gemv_avx2, 0x78           ; UWOP_SAVE_XMM128 xmm7
        dw 1
        db avx2_p_x6    - q4_gemv_avx2, 0x68           ; UWOP_SAVE_XMM128 xmm6
        dw 0
        db avx2_p_alloc - q4_gemv_avx2, ((FRAME - 8) / 8) << 4 | 2  ; UWOP_ALLOC_SMALL
        dw 0                                           ; pad to even slot count

section .pdata  rdata align=4
        dd q4_gemv_avx2 wrt ..imagebase, avx2_end wrt ..imagebase, avx2_xdata wrt ..imagebase
%endif
