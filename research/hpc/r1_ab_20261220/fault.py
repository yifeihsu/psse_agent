"""Pure Slurm retry policy. Call only on the latest terminal allocation record.

Use sacct -X -P JobIDRaw,State,ExitCode,ElapsedRaw,NodeList for the job.
The scheduler's reason for pending does not identify a failed attempt's cause.
For FAILED supply the unedited scontrol show node -o record for this one host.
"""
import re


def valid_host(node: str) -> bool:
    """One concrete hostname, never an option, hostlist or Slurm placeholder."""
    return (isinstance(node, str)
            and node.lower() not in {'none', 'unknown', 'null', 'n/a', 'unassigned'}
            and re.fullmatch(r'[A-Za-z][A-Za-z0-9-]{0,61}[A-Za-z0-9]|[A-Za-z]', node) is not None)


def classify(state: str, exit_code: str, elapsed: int, node: str, started: bool,
             log_exists: bool, node_info: str) -> tuple[bool, str]:
    """Return retry eligibility and an audit reason. Missing launch evidence fails closed.

    started means an application launch marker exists. log_exists means the
    Slurm output is nonempty. On an observation error use None instead of False.
    """
    if state in ('TIMEOUT', 'PREEMPTED', 'NODE_FAIL', 'BOOT_FAIL'):
        return True, 'scheduler_' + state.lower()
    if state != 'FAILED' or exit_code != '0:53':
        return False, 'not_retryable'
    if type(elapsed) is not int or not 0 <= elapsed <= 5:
        return False, 'not_immediate'
    if started is not False or log_exists is not False:
        return False, 'launch_or_output_not_excluded'
    if not valid_host(node) or not isinstance(node_info, str):
        return False, 'invalid_host_or_missing_node_record'

    # Ignore incidental text such as NodeHostName, CPUState and ReasonTime.
    if re.findall(r'(?<!\S)NodeName=(\S*)', node_info) != [node]:
        return False, 'missing_ambiguous_or_unmatched_node'
    states = re.findall(r'(?<!\S)State=(\S*)', node_info)
    if len(states) != 1 or sorted(states[0].split('+')) != ['DOWN', 'DRAIN', 'NOT_RESPONDING']:
        return False, 'unconfirmed_node_outage'
    # A drained node or a quota reason alone does not imply an FS error.
    reasons = re.findall(r'(?<!\S)Reason=([^\r\n]*)', node_info)
    if (len(reasons) != 1 or len(re.findall(r'(?<!\S)Reason=', node_info)) != 1
            or not re.fullmatch(r'(?:FS|file\s*system)\s+error\s*:\s*not\s+responding'
                                r'(?:\s+\[[^\]]+\])?(?:\s+\w+=.*)?',
                                reasons[0].strip(), re.IGNORECASE)):
        return False, 'unconfirmed_filesystem_failure'
    return True, 'failed_launch_0_53_confirmed_fs_outage'
