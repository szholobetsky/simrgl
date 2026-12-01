# expr.py
from calc import add, sub, mult

# Evaluate the expression for a = 1, b = 5, c = 6
result = sub(mult(5, 5), mult(4, mult(1, 6)))
print(result)
