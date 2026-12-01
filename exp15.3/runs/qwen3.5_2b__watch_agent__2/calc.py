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

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    
    # Add tests for new functions
    print(add(3, 5))
    print(sub(7, 3))
    print(mult(4, 6))
