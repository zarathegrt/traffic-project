# utils.py
def classify_traffic(vehicle_count):
    """
    Classify traffic congestion based on vehicle count
    
    Parameters:
    vehicle_count (int): Number of vehicles detected
    
    Returns:
    str: Congestion level (Low Traffic, Medium Traffic, High Traffic)
    """
    if vehicle_count <= 5:
        return "Low Traffic"
    elif vehicle_count <= 15:
        return "Medium Traffic"
    else:
        return "High Traffic"