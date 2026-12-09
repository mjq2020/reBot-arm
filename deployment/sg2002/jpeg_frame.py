"""Decode a policy-sized JPEG with reCamera's OpenCV 3 runtime."""
import ctypes as ct


class Size(ct.Structure):
    _fields_ = [("width", ct.c_int), ("height", ct.c_int)]


class JpegFrame:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.lib = ct.CDLL("libopencv_imgcodecs.so.3.2")
        ptr, integer = ct.c_void_p, ct.c_int
        for name, ret, args in [
            ("cvCreateMatHeader", ptr, [integer, integer, integer]),
            ("cvSetData", None, [ptr, ptr, integer]),
            ("cvDecodeImage", ptr, [ptr, integer]),
            ("cvGetRawData", None, [ptr, ct.POINTER(ptr), ct.POINTER(integer), ct.POINTER(Size)]),
            ("cvReleaseMat", None, [ct.POINTER(ptr)]),
            ("cvReleaseImage", None, [ct.POINTER(ptr)]),
        ]:
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = ret, args

    def decode_rgb(self, jpeg):
        mat = ct.c_void_p(self.lib.cvCreateMatHeader(1, len(jpeg), 0))
        if not mat:
            raise MemoryError("OpenCV input allocation failed")
        im = ct.c_void_p()
        try:
            self.lib.cvSetData(mat, jpeg, len(jpeg))
            im = ct.c_void_p(self.lib.cvDecodeImage(mat, 1))
            if not im:
                raise ValueError("JPEG decode failed")
            data, stride, size = ct.c_void_p(), ct.c_int(), Size()
            self.lib.cvGetRawData(im, ct.byref(data), ct.byref(stride), ct.byref(size))
            if (size.width, size.height, stride.value) != (self.width, self.height, self.width * 3):
                raise ValueError("Unexpected OpenCV frame layout")
            bgr = ct.string_at(data, stride.value * size.height)
            return bgr[2::3] + bgr[1::3] + bgr[0::3]
        finally:
            if im:
                self.lib.cvReleaseImage(ct.byref(im))
            self.lib.cvReleaseMat(ct.byref(mat))
