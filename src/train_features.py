"""Feature-model entry point; model3.py remains supported."""
try:
    from .baseline import main
except ImportError:
    from baseline import main

if __name__ == '__main__':
    main(3)
