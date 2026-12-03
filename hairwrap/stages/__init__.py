"""Pipeline stages, in run order. Each stage reads the previous stages' files from the job's output folder."""
ORDER = ['prepare', 'landmarks', 'fit', 'shell', 'face_clear', 'contact', 'export']


def get(name):
    import importlib
    return importlib.import_module(f'{__name__}.{name}')
