def image_size_from_area(area: float, aspect_ratio: float, multiple: int = 1) -> tuple[int, int]:
    if area <= 0:
        raise ValueError("Image area must be positive")
    return (
        max(1, round((area / aspect_ratio) ** 0.5 / multiple)) * multiple,
        max(1, round((area * aspect_ratio) ** 0.5 / multiple)) * multiple,
    )
