# expr.py

# Import required functions from calc module
from calc import add, sub, mult

# Define values
a = 1
b = 5
c = 6

# Perform the expression: sub(mult(b, b), mult(4, mult(a, c)))
result = sub(mult(b, b), mult(4, mult(a, c)))

# Print the result
print(result)
