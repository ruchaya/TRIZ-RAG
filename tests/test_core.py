from local_triz.triz.skills.core import formulate, ifr, contradiction, sufield
def test_triz_skills_are_auditable():
    f=formulate('TC-X','Increasing camera quality improves monitoring, but cleaning is costly.')
    assert f['is_inventive_problem'] and 'without manual action' in ifr(f)['system_ifr']
    assert len(contradiction(f)['principles']) == 3
    assert sufield(f)['interaction_type'] == 'harmful or insufficient'
