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
    # Test division logic (preserves previous behavior)
    result1 = divide(10, 2)
    result2 = divide(5, 0)

    # Test new arithmetic functions
    print("add: ", add(3, 4))      # Output: 7
    print("sub: ", sub(10, 3))     # Output: 7
    print("mult:", mult(2, 3))     # Output: 6
