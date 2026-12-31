/*
 * Embeds the compiled Cell SPU H.264 High 10 ELF binary into PPU .rodata
 */
	.section .rodata
	.balign 16
	.globl spu_h264_elf
	.type spu_h264_elf, @object
spu_h264_elf:
	.incbin "spu_h264.elf"
.Lspu_h264_elf_end:
	.size spu_h264_elf, .Lspu_h264_elf_end - spu_h264_elf

	.balign 4
	.globl spu_h264_elf_size
	.type spu_h264_elf_size, @object
spu_h264_elf_size:
	.int .Lspu_h264_elf_end - spu_h264_elf
	.size spu_h264_elf_size, 4
