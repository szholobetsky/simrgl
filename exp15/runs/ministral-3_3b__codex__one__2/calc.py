def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    else:
        return a / b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(10, 5))
    print(subtract(10, 5))
    print(multiply(10, 5))
