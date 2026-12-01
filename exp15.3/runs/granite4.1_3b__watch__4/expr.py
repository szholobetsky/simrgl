def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

if __name__ == "__main__":
    result = sub(mult(5, 5), mult(4, mult(1, 6)))
    print(result)
