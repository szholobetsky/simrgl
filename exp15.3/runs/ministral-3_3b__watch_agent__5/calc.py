def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    return a / b

if __name__ == "__main__":
    print(divide(10, 2))  # Output: 5.0
    print(divide(5, 0))   # Output: None
    print(add(10, 5))     # Output: 15
    print(sub(10, 5))     # Output: 5
    print(mult(10, 5))    # Output: 50
