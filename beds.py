#!/usr/bin/env python3
"""Royalty-free background music for ClipForge, generated with FFmpeg (no files, no downloads).

make_bed(mood, seconds, out_wav) writes a stereo 44.1 kHz WAV of the given length.
Moods: dark, tense, action, emotional.
Sub-bass is cut (phone speakers cannot play it) and the level is set after that, so the music is
clearly audible on a phone.
"""
import re
import subprocess
from pathlib import Path

MOODS = ("dark", "tense", "action", "emotional")


def _harm(f, n=5, amp=1.0):
    """Expression for a rich, saw-like tone at frequency f (a string or number)."""
    parts = [f"{amp / (k + 1):.3f}*sin(2*PI*{k + 1}*{f}*t)" for k in range(n)]
    return "(" + "+".join(parts) + ")"


def _src(expr, d):
    return ["-f", "lavfi", "-i", f"aevalsrc='{expr}':s=44100:d={d:.2f}"]


def _noise(color, amp, d):
    return ["-f", "lavfi", "-i", f"anoisesrc=c={color}:r=44100:a={amp}:d={d:.2f}"]


def _graph(mood, d):
    """Return (input_args, filter_complex) for a mood."""
    if mood == "dark":
        drone = f"0.22*({_harm(82.41)}+{_harm(82.77)}+0.6*{_harm(123.47)})*(0.65+0.35*sin(2*PI*0.07*t))"
        beat = ("0.9*(sin(2*PI*70*t)+0.6*sin(2*PI*140*t)+0.35*sin(2*PI*280*t))"
                "*exp(-9*mod(t,1.4))*(1-exp(-400*mod(t,1.4)))"
                "+0.55*(sin(2*PI*62*t)+0.6*sin(2*PI*124*t)+0.3*sin(2*PI*248*t))"
                "*exp(-10*mod(t+1.4-0.34,1.4))*(1-exp(-400*mod(t+1.4-0.34,1.4)))")
        eerie = "0.07*sin(2*PI*698.46*t)*pow(0.5+0.5*sin(2*PI*0.06*t+1),2)"
        inputs = _src(drone, d) + _src(beat, d) + _src(eerie, d) + _noise("pink", 0.35, d)
        fc = ("[0:a]lowpass=f=1800[a0];"
              "[1:a]acopy[a1];"
              "[2:a]vibrato=f=4.5:d=0.25[a2];"
              "[3:a]bandpass=f=700:width_type=h:w=900,tremolo=f=0.13:d=0.8,volume=0.6[a3];"
              "[a0][a1][a2][a3]amix=inputs=4:normalize=0:weights=1.0 0.9 0.7 0.8,"
              "aecho=0.7:0.6:300|600:0.25|0.15,highpass=f=110,aformat=channel_layouts=stereo[out]")
    elif mood == "tense":
        pulse = "0.8*(sin(2*PI*95*t)+0.5*sin(2*PI*190*t)+0.3*sin(2*PI*380*t))*exp(-13*mod(t,0.5))*(1-exp(-400*mod(t,0.5)))"
        cluster = ("0.13*(sin(2*PI*220*t)+sin(2*PI*233.08*t)+0.7*sin(2*PI*329.63*t)"
                   "+0.4*sin(2*PI*440*t))*(0.7+0.3*sin(2*PI*0.11*t))")
        tick = "(random(0)*2-1)*exp(-55*mod(t,0.25))*0.4"
        inputs = _src(pulse, d) + _src(cluster, d) + _src(tick, d)
        fc = ("[0:a]acopy[a0];"
              "[1:a]tremolo=f=6:d=0.35[a1];"
              "[2:a]highpass=f=4000,volume=0.25[a2];"
              "[a0][a1][a2]amix=inputs=3:normalize=0:weights=1.0 0.9 0.6,"
              "aecho=0.7:0.6:200|450:0.2|0.12,highpass=f=110,aformat=channel_layouts=stereo[out]")
    elif mood == "action":
        kick = "0.95*sin(2*PI*(55+110*exp(-30*mod(t,0.5)))*mod(t,0.5))*exp(-6*mod(t,0.5))+0.25*(random(0)*2-1)*exp(-120*mod(t,0.5))"
        bass = f"0.28*{_harm('(if(lt(mod(t,4),3),82.41,98))', n=6)}*exp(-5*mod(t,0.25))*(1-exp(-300*mod(t,0.25)))"
        snare = "(random(0)*2-1)*exp(-22*mod(t+0.25,0.5))*0.5"
        hat = "(random(0)*2-1)*exp(-70*mod(t,0.125))*0.3"
        inputs = _src(kick, d) + _src(bass, d) + _src(snare, d) + _src(hat, d)
        fc = ("[0:a]acopy[a0];"
              "[1:a]lowpass=f=2200[a1];"
              "[2:a]bandpass=f=2500:width_type=h:w=3500,volume=0.5[a2];"
              "[3:a]highpass=f=6000,volume=0.3[a3];"
              "[a0][a1][a2][a3]amix=inputs=4:normalize=0:weights=1.0 0.9 0.7 0.5,"
              "acompressor=threshold=0.25:ratio=3:attack=5:release=60,"
              "highpass=f=110,aformat=channel_layouts=stereo[out]")
    else:  # emotional
        pad = ("0.16*(0.9*sin(2*PI*110*t)+0.8*sin(2*PI*164.81*t)+0.8*sin(2*PI*220*t)"
               "+0.6*sin(2*PI*261.63*t)+0.5*sin(2*PI*329.63*t)+0.3*sin(2*PI*440*t))"
               "*(0.7+0.3*sin(2*PI*0.09*t))")
        m = "mod(t,0.75)"
        idx = "floor(mod(t/0.75,6))"
        freq = (f"if(lt({idx},1),220,if(lt({idx},2),261.63,if(lt({idx},3),329.63,"
                f"if(lt({idx},4),392,if(lt({idx},5),329.63,261.63)))))")
        arp = f"0.32*(sin(2*PI*({freq})*t)+0.35*sin(4*PI*({freq})*t))*(1-exp(-90*{m}))*exp(-2.6*{m})"
        inputs = _src(pad, d) + _src(arp, d)
        fc = ("[0:a]tremolo=f=0.25:d=0.25[a0];"
              "[1:a]acopy[a1];"
              "[a0][a1]amix=inputs=2:normalize=0:weights=1.0 0.9,"
              "aecho=0.8:0.7:400|700:0.35|0.25,highpass=f=110,aformat=channel_layouts=stereo[out]")
    return inputs, fc


def _mean_db(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True, timeout=120)
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
    return float(m.group(1)) if m else -20.0


def make_bed(mood, seconds, out_wav, target_mean_db=-9.0):
    """Generate a mood bed of about `seconds` seconds. Returns the Path of the WAV."""
    mood = mood if mood in MOODS else "dark"
    d = max(8.0, float(seconds))
    out_wav = Path(out_wav)
    raw = out_wav.with_name(out_wav.stem + "_raw.wav")
    inputs, fc = _graph(mood, d)
    r = subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[out]",
                        "-t", f"{d:.2f}", "-ar", "44100", str(raw)],
                       capture_output=True, text=True, timeout=240)
    if r.returncode != 0:
        raise RuntimeError("bed generation failed: " + r.stderr[-300:])
    gain = max(-12.0, min(24.0, target_mean_db - _mean_db(raw)))
    r = subprocess.run(["ffmpeg", "-y", "-i", str(raw), "-af",
                        f"volume={gain:.1f}dB,alimiter=limit=0.9:level=disabled,"
                        f"afade=t=in:st=0:d=1.0", str(out_wav)],
                       capture_output=True, text=True, timeout=120)
    raw.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError("bed levelling failed: " + r.stderr[-300:])
    return out_wav


if __name__ == "__main__":
    import sys
    mood = sys.argv[1] if len(sys.argv) > 1 else "dark"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30
    print(make_bed(mood, secs, f"bed_{mood}.wav"))
