def add(a, b):
    """Return the sum of a and b."""
    return a + b

def subtract(a, b):
    """Return the difference of a and b (a - b)."""
    return a - b

def multiply(a, b):
    """Return the product of a and b."""
    return a * b

def divide(a, b):
    """Return the division of a by b.

    If b is zero, the function returns None to avoid ZeroDivisionError.
    """
    if b == 0:
        return None
    else:
        return a / b

def power(a, b):
    """Return a raised to the power of b (a ** b)."""
    return a ** b

def modulus(a, b):
    """Return the remainder of a divided by b."""
    if b == 0:
        raise ValueError("Division by zero is undefined for modulus.")
    else:
        return a % b

if __name__ == "__main__":
    # Example usage of new functions
    print("")
    print("Addition:")
    print(add(5, 3))
    print("Subtraction:")
    print(subtract(5, 3))
    print("Multiplication:")
    print(multiply(5, 3))
    print("Division:")
    print(divide(10, 2))
    print(divide(5, 0))
    print("Power:")
    print(power(2, 3))
    print("Modulus:")
    print(modulus(10, 3))
    print(modulus(10, 0))
