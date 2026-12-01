import calc

print("Testing add:")
print(calc.add(5, 3))

print("\nTesting sub:")
print(calc.sub(10, 4))

print("\nTesting mult:")
print(calc.mult(4, 6))

print("\nTesting divide:")
print(calc.divide(10, 2))

print("\nTesting divide by zero:")
print(calc.divide(5, 0))

print("\nTesting mult by zero:")
print(calc.mult(3, 0))

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    else:
        return a / b
