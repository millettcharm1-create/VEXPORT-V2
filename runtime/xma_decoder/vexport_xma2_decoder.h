#ifndef VEXPORT_XMA2_DECODER_H
#define VEXPORT_XMA2_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VEXPORT_XMA2_PACKET_BYTES 2048u

typedef struct VexportXma2Decoder VexportXma2Decoder;
typedef struct VexportXma2PcmBlock VexportXma2PcmBlock;

enum VexportXma2Status {
  VEXPORT_XMA2_OK = 0,
  VEXPORT_XMA2_INVALID_ARGUMENT = 1,
  VEXPORT_XMA2_INVALID_FORMAT = 2,
  VEXPORT_XMA2_BAD_PACKET_SIZE = 3,
  VEXPORT_XMA2_OUT_OF_MEMORY = 4,
  VEXPORT_XMA2_DECODER_FAILURE = 5,
  VEXPORT_XMA2_PANIC = 6,
};

int32_t vexport_xma2_decoder_create(uint32_t sample_rate, uint32_t channels,
                                    VexportXma2Decoder **out_decoder);
/* Like vexport_xma2_decoder_create, but decodes like the console's XMA hardware: the first
   frame is kept and there is no 64-sample start skip; the caller applies the context's skip. */
int32_t vexport_xma2_decoder_create_hardware(uint32_t sample_rate, uint32_t channels,
                                             VexportXma2Decoder **out_decoder);
int32_t vexport_xma2_decode_buffer(VexportXma2Decoder *decoder,
                                   const uint8_t *input, size_t input_len,
                                   VexportXma2PcmBlock **out_block);
void vexport_xma2_decoder_destroy(VexportXma2Decoder *decoder);
const int16_t *vexport_xma2_pcm_data(const VexportXma2PcmBlock *block);
size_t vexport_xma2_pcm_sample_count(const VexportXma2PcmBlock *block);
void vexport_xma2_pcm_destroy(VexportXma2PcmBlock *block);

#ifdef __cplusplus
}
#endif

#endif
