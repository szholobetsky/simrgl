def divide(a, b):
    if b == 0:
        return None
    return a / b

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

# Test cases
print(divide(10, 2))  # Expected: 5.0
print(divide(5, 0))   # Expected: None
print(divide(0, 3))   # Edge case: 0 / 3 = 0.0
print(add(2, 3))      # Expected: 5
print(sub(5, 2))      # Expected: 3
print(mult(4, 3))     # Expected: 12
