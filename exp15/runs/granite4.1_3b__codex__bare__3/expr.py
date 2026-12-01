# expr.py

import add
import sub
import mult

# Calculate the result using the provided values
a = 1
b = 5
c = 6

result = sub(mult(b, b), mult(4, mult(a, c)))

print(result)
