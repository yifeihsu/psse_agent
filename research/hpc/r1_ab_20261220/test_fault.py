"""Exercise launch-retry classification offline, including the gb007 failure."""
import unittest

if __package__:
    from .fault import classify, valid_host
else:
    from fault import classify, valid_host


FLAGS = 'DOWN+DRAIN+NOT_RESPONDING'
FS_REASON = 'FS error : Not responding'
INFO = ('NodeName=gb007 Arch=x86_64 NodeHostName=gb007 Feature=b200 '
        f'State={FLAGS} ThreadsPerCore=1 '
        f'Reason={FS_REASON} [slurm@2026-12-17T16:21:08]')


def decision(**changes):
    fields = dict(state='FAILED', exit_code='0:53', elapsed=0, node='gb007',
                  started=False, log_exists=False, node_info=INFO)
    fields.update(changes)
    retry, reason = classify(**fields)
    if not isinstance(reason, str) or not reason:
        raise AssertionError('every decision must record a reason')
    return retry


class TestFault(unittest.TestCase):
    def test_observed_launch_failure(self):
        for elapsed in [0, 1, 5]:
            self.assertTrue(decision(elapsed=elapsed))
        self.assertTrue(decision(node='gr105', node_info=INFO.replace('gb007', 'gr105')))
        self.assertTrue(decision(node_info=INFO.replace(FLAGS, 'DOWN+NOT_RESPONDING+DRAIN')
                                 .replace(FS_REASON, 'Filesystem error: not responding') + '\n'))

    def test_scheduler_retry_keeps_ordinary_checkpoint_recovery(self):
        for state in ('TIMEOUT', 'PREEMPTED', 'NODE_FAIL', 'BOOT_FAIL'):
            self.assertTrue(decision(state=state, elapsed=6000, exit_code='0:15',
                                     node_info=None, started=True, log_exists=True))

    def test_no_general_failure_retry(self):
        for state in ['COMPLETED', 'OUT_OF_MEMORY', 'CANCELLED', 'CANCELLED by 0',
                      'RUNNING', 'PENDING', 'FAILED+', 'UNKNOWN', '', None]:
            self.assertFalse(decision(state=state))
        for code in ('1:0', '0:9', '0:0', '1:53', '0:530', '0:53 ', '', None):
            self.assertFalse(decision(exit_code=code))
        for time in (-1, 6, 3600, False, 0.0, '0', None):
            self.assertFalse(decision(elapsed=time))

    def test_marker_or_log_is_a_veto(self):
        for field in ('started', 'log_exists'):
            for value in (None, True, 0, 'False'):
                self.assertFalse(decision(**{field: value}))

    def test_hostlist_and_partial_node_match_are_rejected(self):
        for node in ['ga012', 'gh012', 'gr105', 'gb007', 'compute-001']:
            self.assertTrue(valid_host(node))
        for node in ['gb007\n', '-o', 'g[001-003]', 'gb007,gb008', 'gb007 ', 'gb007/1',
                     'gb007;cmd', 'UNKNOWN', '(null)', 'None assigned', 'None', 'NULL', '', None]:
            self.assertFalse(valid_host(node))
            self.assertFalse(decision(node=node))
        for record in (None, '', INFO.replace('NodeName=', 'NodeHostName='),
                       INFO.replace('NodeName=gb007', 'NodeName=gb0070'),
                       INFO+'\n'+INFO, INFO+' State=IDLE', INFO+' Reason=maintenance'):
            self.assertFalse(decision(node_info=record))

    def test_outage_needs_both_state_and_reason(self):
        for flags in ('IDLE', 'ALLOCATED', 'UNKNOWN', 'DRAIN', 'DOWN+DRAIN',
                      'DOWN+NOT_RESPONDING', 'NOT_RESPONDING', FLAGS+'+IDLE'):
            self.assertFalse(decision(node_info=INFO.replace(FLAGS, flags)))
        for reason in ('QOSMaxGRESPerUser', 'Priority', 'FS error', '', 'No FS error : Not responding',
                       'scheduled maintenance', 'FS error : Not responding previously resolved'):
            self.assertFalse(decision(node_info=INFO.replace(FS_REASON, reason)))


if __name__ == '__main__':
    unittest.main()
