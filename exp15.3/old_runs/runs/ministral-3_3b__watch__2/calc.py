def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("division by zero")
    return a / b

if __name__ == "__main__":
    print(add(10, 2))
    print(sub(10, 2))
    print(mult(10, 2))
    print(divide(10, 2))
    print(divide(5, 0))
