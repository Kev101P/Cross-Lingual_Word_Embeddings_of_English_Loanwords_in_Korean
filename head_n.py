import sys

inp, outp, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(inp, "r", encoding="utf-8", errors="ignore") as f_in, \
     open(outp, "w", encoding="utf-8") as f_out:
    for i, line in enumerate(f_in):
        if i >= n:
            break
        f_out.write(line)
print("done:", outp)