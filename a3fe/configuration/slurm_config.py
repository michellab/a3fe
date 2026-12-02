"""Configuration classes for SLURM configuration."""

__all__ = [
    "SlurmConfig",
]

import os as _os
import re as _re
import subprocess as _subprocess
from typing import Dict as _Dict
from typing import List as _List

import yaml as _yaml
from pydantic import BaseModel as _BaseModel
from pydantic import ConfigDict as _ConfigDict
from pydantic import Field as _Field


class SlurmConfig(_BaseModel):
    """
    Pydantic model for holding a SLURM configuration.
    """

    partition: str = _Field("default", description="SLURM partition to submit to.")
    time: str = _Field("24:00:00", description="Time limit for the SLURM job.")
    gres: str = _Field(
        "gpu:1",
        description="Resources to request. Set to an empty string to omit --gres.",
    )
    nodes: int = _Field(1, ge=1)
    ntasks_per_node: int = _Field(1, ge=1)
    output: str = _Field(
        "slurm-%A.%a.out", description="Output file for the SLURM job."
    )
    extra_options: _Dict[str, str] = _Field(
        {}, description="Extra options to pass to SLURM. For example, {'account': 'qt'}"
    )
    prepend_script_lines: _List[str] = _Field(
        default_factory=list,
        description="Lines to write after the SLURM directives and before the job command.",
    )
    queue_check_interval: int = _Field(
        30, ge=1, description="Interval in seconds between SLURM queue status checks."
    )
    job_submission_wait: int = _Field(
        300, ge=1, description="Wait time in seconds for job submission to SLURM queue."
    )

    model_config = _ConfigDict(validate_assignment=True)

    def get_submission_cmds(
        self, cmd: str, run_dir: str, script_name: str = "a3fe"
    ) -> _List[str]:
        """
        Generates the SLURM submission commands list based on the configuration.

        Parameters
        ----------
        cmd : str
            Command to run during the SLURM job.

        run_dir : str
            Directory to submit the SLURM job from.

        script_name : str, optional, default="a3fe"
            Name of the script file to write. Note that when running many jobs from the
            same directory, this should be unique to avoid overwriting the script file.

        Returns
        -------
        List[str]
            The list of SLURM arguments.
        """
        # First, write the script to a file
        script_path = _os.path.join(run_dir, f"{script_name}.sh")

        slurm_attributes = (
            "partition",
            "time",
            "gres",
            "nodes",
            "ntasks_per_node",
            "output",
        )
        script_lines = ["#!/bin/bash"]
        for attribute in slurm_attributes:
            value = getattr(self, attribute)
            if value:
                option = attribute.replace("_", "-")
                script_lines.append(f"#SBATCH --{option}={value}")

        for key, value in self.extra_options.items():
            script_lines.append(f"#SBATCH --{key}={value}")

        script_lines.append("")
        # Use the default for configurations saved before this field was added.
        script_lines.extend(getattr(self, "prepend_script_lines", ()))
        script_lines.append(cmd)

        with open(script_path, "w") as f:
            f.write("\n".join(script_lines) + "\n")

        return ["sbatch", f"--chdir={run_dir}", script_path]

    def get_slurm_output_file_base(self, run_dir: str) -> str:
        """
        Get the base name of the SLURM output file.

        Parameters
        ----------
        run_dir : str
            Directory the job was submitted from.

        Returns
        -------
        str
            The base name of the SLURM output file.
        """
        output = self.extra_options.get("output", self.output) or "slurm-%j.out"
        return _os.path.join(run_dir, output.split("%", 1)[0])

    @classmethod
    def get_default_partition(cls) -> "str":
        """Get the default SLURM partition."""
        sinfo = _subprocess.run(
            ["sinfo", "-o", "%P", "-h"], stdout=_subprocess.PIPE, text=True
        )
        # Search for the default queue (marked with "*", then throw away the "*")
        return _re.search(r"([^\s]+)(?=\*)", sinfo.stdout).group(1)

    def dump(self, save_dir: str) -> None:
        """
        Dumps the configuration to a YAML file.

        Parameters
        ----------
        save_dir : str
            Directory to save the YAML file to.
        """
        model_dict = self.model_dump()

        save_path = save_dir + "/" + self.get_file_name()
        with open(save_path, "w") as f:
            _yaml.dump(model_dict, f, default_flow_style=False)

    @classmethod
    def load(cls, load_dir: str) -> "SlurmConfig":
        """
        Loads the configuration from a YAML file.

        Parameters
        ----------
        load_dir : str
            Directory to load the YAML file from.

        Returns
        -------
        SlurmConfig
            The loaded configuration.
        """
        with open(load_dir + "/" + cls.get_file_name(), "r") as f:
            model_dict = _yaml.safe_load(f)
        return cls(**model_dict)

    @staticmethod
    def get_file_name() -> str:
        """
        Get the name of the SLURM configuration file.
        """
        return "slurm_config.yaml"
