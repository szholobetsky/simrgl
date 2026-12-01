# expr.py
from calc import add, sub, mult

# Calculate the result using the imported functions
result = sub(mult(5, 5), mult(4, mult(1, 6)))
print(result)
