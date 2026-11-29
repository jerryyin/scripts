"""pytest plugin (tokenspeed/cpu-tests): install cpu_standin's gfx950 stand-in in the pytest process at plugin
import (before any conftest imports tokenspeed_kernel): tokenspeed_kernel's platform from the owner fixture
`mi350_platform` (tokenspeed-kernel/test/conftest.py) and a Triton driver that answers target queries without
a device, so CPU tests import without one."""
import cpu_standin

cpu_standin.install()
