"""Reset the board, record its serial output until DONE, save it unchanged.
Usage: python capture.py COM3 out.csv"""
import sys, time
from pathlib import Path
import serial

port, out = sys.argv[1], Path(sys.argv[2])
sp = serial.serial_for_url(port, baudrate=115200, timeout=0.5, do_not_open=True)
sp.dtr = False
sp.rts = False
sp.open()
sp.rts = True                       # EN low: hold the chip in reset
time.sleep(0.1)
sp.reset_input_buffer()
sp.rts = False                      # release: firmware starts from the beginning

if sys.platform == "win32":        # ask Windows not to sleep on its idle timer (a closed lid still sleeps)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

SILENT_S = 180                      # longest quiet time while the board is working
lines, buf, hinted, total, seen, errors, done = [], b"", False, 0, 0, 0, False
cfg = {}

def stop(why):
    """Stop, but keep what arrived in a file whose name says it is not a complete run."""
    note = "Nothing was saved."
    if seen:
        part = out.with_suffix(".partial.txt")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_text("\n".join(lines) + "\n", encoding="utf-8")
        note = f"{seen} of {total} measurements kept in {part.name}. Do not analyse it; run again."
    sys.exit(f"\n{why} {note}")

quiet = 0                           # seconds without data, counted while this program is really running
tick = time.time()
try:
    while not done:
        try:
            chunk = sp.read(4096)   # returns after 0.5 s at most
        except serial.SerialException as e:
            stop(f"The USB connection to the board was lost ({e}).")
        gap, tick = time.time() - tick, time.time()
        if gap > 20:                # one pass takes about 0.5 s, so the PC was suspended or frozen
            stop(f"This program was frozen for {gap:.0f} s. The laptop probably went to sleep.")
        if chunk:
            quiet = 0
            buf += chunk
        else:
            quiet += 0.5
            if quiet > 10 and not hinted and not lines:
                print("Nothing received for 10 s. Press RESET on the board.", flush=True)
                hinted = True
            if quiet > SILENT_S:
                stop(f"The board sent nothing for {SILENT_S} s while the laptop was awake.")
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            s = raw.decode("ascii", errors="replace").strip()
            if s.startswith("META,exp,"):            # (re)start: drop anything before it
                lines, seen, errors, total, cfg = [], 0, 0, 0, {}
            if not s.startswith(("META,", "HEAD,", "DATA,", "ERROR,", "DONE", "ARENA,", "NOFIT,", "SKIP,", "CAL,")):
                if "Guru Meditation" in s or "abort()" in s:
                    sys.exit("Firmware crashed: " + s)
                continue
            lines.append(s)
            f = s.split(",")
            if f[0] == "META":
                cfg[f[1]] = f[2]
                if "rounds" in cfg and "conditions" in cfg:
                    total = int(cfg["rounds"]) * int(cfg["conditions"])
            elif f[0] in ("DATA", "SKIP"):
                seen += 1
                if seen % 5 == 0 or seen == total:
                    print(f"\r{seen}/{total} measurements", end="", flush=True)
            elif f[0] == "ERROR":
                errors += 1
                print("\n" + s, flush=True)
            elif f[0] == "DONE":
                done = True
finally:
    sp.close()
print()
if seen != total or total == 0:
    stop(f"Incomplete: {seen} of {total} measurements. Serial data was lost.")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Saved", out)
sys.exit(1 if errors else 0)
