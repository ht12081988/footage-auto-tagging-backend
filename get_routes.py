import sys
sys.path.append('e:/Pro/Footage Auto Tagging/backend')
from main import app
routes = []
for route in app.routes:
    if hasattr(route, "methods") and hasattr(route, "path"):
        methods = ", ".join(route.methods)
        routes.append(f"{methods} {route.path}")
print("\n".join(routes))
