#!/bin/bash
cat > /app/expr.py <<'PY'
from calc import add, sub, mult

a, b, c = 1, 5, 6
print(sub(mult(b, b), mult(4, mult(a, c))))
PY
