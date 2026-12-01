def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("division by zero")
    return a / b

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(5, 3))
    print(sub(5, 3))
    print(mult(5, 3))
