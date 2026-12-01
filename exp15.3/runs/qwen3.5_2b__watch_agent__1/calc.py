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

if __name__ == "__main__":
    print(divide(10, 2))      # Should output: 5.0
    print(divide(5, 0))       # Should output: None
    print(add(3, 4))          # Should output: 7
    print(sub(10, 5))         # Should output: 5
    print(mult(2, 3))         # Should output: 6
