// Linux entry for the compiled board loop appended by build_grasp.py.
package main

import (
	"fmt"
	"os"
	"syscall"
)

func main() {
	executable, err := os.Executable()
	if err == nil {
		err = os.Setenv("LD_LIBRARY_PATH", "/usr/lib:/lib:/mnt/system/lib:/mnt/system/usr/lib:/mnt/system/usr/lib/3rd:/mnt/system/lib/3rd")
	}
	if err == nil {
		args := append([]string{"/usr/bin/python3", "-Bu", executable}, os.Args[1:]...)
		err = syscall.Exec(args[0], args, os.Environ())
	}
	fmt.Fprintln(os.Stderr, "grasp:", err)
	os.Exit(1)
}
