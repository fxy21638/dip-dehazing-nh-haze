from .data import read,path,extreme,dense_region
def masks(s):
    x=read(path(s))
    return extreme(x),dense_region(x)
