"""Copy standard input to a file, each line with the seconds since this filter started.

    trainer ... 2>&1 | python -u stamp.py trainer.log

A progress bar redraws its line with a carriage return; those pieces are kept in the file and not echoed.
The seconds are those at which a line arrived here, so with an unbuffered trainer the gap between two
logged optimizer steps is the time the later step took.
"""
import sys
import time


def main() -> int:
    start = time.monotonic()
    read = getattr(sys.stdin.buffer, "read1", sys.stdin.buffer.read)
    pending = b""
    with open(sys.argv[1], "a", encoding="utf-8", errors="replace") as out:
        while True:
            chunk = read(65536)
            if not chunk:
                break
            pending += chunk
            while True:
                cuts = [index for index in (pending.find(b"\n"), pending.find(b"\r")) if index >= 0]
                if not cuts:
                    break
                cut = min(cuts)
                line, end, pending = pending[:cut], pending[cut:cut + 1], pending[cut + 1:]
                text = line.decode("utf-8", "replace").rstrip()
                if not text.strip():
                    continue
                out.write(f"{time.monotonic() - start:10.3f} {text}\n")
                out.flush()
                if end == b"\n" and "it/s]" not in text and "s/it]" not in text:
                    print(text, flush=True)
        if pending.strip():
            out.write(f"{time.monotonic() - start:10.3f} {pending.decode('utf-8', 'replace').rstrip()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
