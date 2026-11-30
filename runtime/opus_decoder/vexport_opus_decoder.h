#ifndef VEXPORT_OPUS_DECODER_H
#define VEXPORT_OPUS_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 120 ms at 48 kHz: the longest Opus packet, in samples per channel. */
#define VEXPORT_OPUS_MAX_FRAMES 5760u

typedef struct VexportOpusDecoder VexportOpusDecoder;

enum VexportOpusStatus {
  VEXPORT_OPUS_OK = 0,
  VEXPORT_OPUS_INVALID_ARGUMENT = 1,
  VEXPORT_OPUS_INVALID_FORMAT = 2,
  VEXPORT_OPUS_DECODER_FAILURE = 3,
  VEXPORT_OPUS_OUT_OF_MEMORY = 4,
  VEXPORT_OPUS_PANIC = 5,
  VEXPORT_OPUS_BUFFER_TOO_SMALL = 6,
};

int32_t vexport_opus_decoder_create(uint32_t sample_rate, uint32_t channels,
                                    VexportOpusDecoder **out_decoder);
uint32_t vexport_opus_decoder_channels(const VexportOpusDecoder *decoder);
int32_t vexport_opus_decode_packet(VexportOpusDecoder *decoder,
                                   const uint8_t *input, size_t input_len,
                                   float *out, size_t out_capacity_frames,
                                   uint32_t *out_frames);
int32_t vexport_opus_decoder_reset(VexportOpusDecoder *decoder);
void vexport_opus_decoder_destroy(VexportOpusDecoder *decoder);
/* Test helper: encodes frame_count interleaved f32 frames to one packet at 48 kHz. */
int32_t vexport_opus_encode_test(const float *input, uint32_t frame_count,
                                 uint32_t channels, uint8_t *out,
                                 size_t out_capacity, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
