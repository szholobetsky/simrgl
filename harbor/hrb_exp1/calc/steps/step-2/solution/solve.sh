#!/bin/bash
cat > /app/calc.py <<'PY'
def divide(a, b):
    if b == 0:
        return None
    return a / b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
PY
