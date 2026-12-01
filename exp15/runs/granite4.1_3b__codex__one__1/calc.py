def divide(a, b):
    if b == 0:
        return None
    return a / b

def multiply(a, b):
    return a * b

def subtract(a, b):
    return a - b

def add(a, b):
    return a + b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(3, 5))
    print(subtract(10, 4))
    print(multiply(6, 7))
