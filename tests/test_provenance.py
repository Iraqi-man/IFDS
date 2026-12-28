import io

from PIL import Image

from src.provenance import read_content_credentials, read_exif


def _jpeg(exif=None):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, "JPEG", **({"exif": exif} if exif else {}))
    return buffer.getvalue()


def test_exif_fields_are_read():
    exif = Image.Exif()
    exif[0x0110] = "TestPhone"
    exif[0x0131] = "TestEditor"
    result = read_exif(_jpeg(exif))
    assert result == {"Model": "TestPhone", "Software": "TestEditor"}


def test_no_exif_and_bad_data_give_empty_result():
    assert read_exif(_jpeg()) == {}
    assert read_exif(b"not an image") == {}


def test_plain_image_has_no_credentials():
    assert read_content_credentials(_jpeg(), "a.jpg")["status"] in {"none", "not_installed"}


def test_unsupported_type():
    assert read_content_credentials(b"", "a.bmp") == {"status": "unsupported"}
