#!/bin/bash
# the oracle (harbor run -a oracle): the indentation fixed, the ZeroDivision bug left
cat > /app/calc.py <<'PY'
def divide(a, b):
    if b == 0:
        return a / b
    else:
        return None

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
PY
