def divide(a, b):
    """Divides two numbers. Returns None if division by zero occurs."""
    if b == 0:
        return None
    else:
        return a / b

if __name__ == "__main__":
    # Test case: valid division
    result1 = divide(10, 2)
    print(f"10 divided by 2 is: {result1}")

    # Test case: zero division (should raise ZeroDivisionError if not caught)
    try:
        result2 = divide(5, 0)
        print(f"5 divided by 0 is: {result2}")
    except ZeroDivisionError:
        print("Zero division prevented!")

    # Test case with floats
    result3 = divide(10.5, 2.0)
    print(f"10.5 divided by 2.0 is: {result3}")
