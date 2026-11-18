import xml.etree.ElementTree as ET


def read_metadata(xml_path):
    metadata = {}

    if xml_path is None:
        return metadata

    root = ET.parse(xml_path).getroot()

    for element in root.iter():
        if element.text and element.text.strip():
            tag = element.tag.split("}")[-1]
            metadata[tag] = element.text.strip()

    return metadata
