"""CompositeSim: コンポジットビデオ生成回路のシミュレーション。"""

from .decoder_ideal import DecoderConfig, Demodulated, IdealDecoder
from .encoder_ideal import EncoderConfig, IdealEncoder
from .timing import FSC_NTSC, VOLTS_PER_IRE, VideoTiming, ntsc_240p, ntsc_480i

__all__ = [
    "FSC_NTSC",
    "VOLTS_PER_IRE",
    "DecoderConfig",
    "Demodulated",
    "EncoderConfig",
    "IdealDecoder",
    "IdealEncoder",
    "VideoTiming",
    "ntsc_240p",
    "ntsc_480i",
]
